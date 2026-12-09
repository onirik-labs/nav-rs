//! The server over stdio, as an agent meets it: a child process and an rmcp client.

use rmcp::model::CallToolRequestParams;
use rmcp::service::RunningService;
use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
use rmcp::{RoleClient, ServiceExt};
use serde_json::{Value, json};
use tokio::process::Command;

type Client = RunningService<RoleClient, ()>;

/// A server with no data directory, whatever the environment the tests run in holds: with one
/// inherited, a file tool could overwrite a real site's files.
async fn connect() -> Client {
    connect_with(|cmd| {
        cmd.env_remove("NAV_MCP_DATA_DIR");
    })
    .await
}

async fn connect_with(configure: impl FnOnce(&mut Command)) -> Client {
    let transport =
        TokioChildProcess::new(Command::new(env!("CARGO_BIN_EXE_nav-mcp")).configure(configure))
            .expect("nav-mcp starts");
    ().serve(transport).await.expect("MCP handshake")
}

/// The tool's text parsed as JSON (or as a string); `Err` with the text for a tool error.
async fn call(c: &Client, tool: &'static str, args: Value) -> Result<Value, String> {
    let mut p = CallToolRequestParams::new(tool);
    if let Value::Object(m) = args {
        p = p.with_arguments(m);
    }
    let r = c.call_tool(p).await.expect("the call is answered");
    let text = r
        .content
        .first()
        .and_then(|c| c.as_text())
        .map(|t| t.text.clone())
        .unwrap_or_default();
    if r.is_error == Some(true) {
        return Err(text);
    }
    Ok(serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

#[tokio::test]
async fn a_goal_through_the_doorway_is_planned_driven_and_reached() {
    let c = connect().await;
    let loaded = call(&c, "load_map", json!({ "map": "doorway" }))
        .await
        .unwrap();
    assert_eq!(loaded["start"]["x"], -2.0);

    let goal = json!({ "x": 2.0, "y": 0.0, "yaw_deg": 0.0 });
    let plan = call(&c, "plan_path", goal.clone()).await.unwrap();
    assert!(plan["length_m"].as_f64().unwrap() >= 4.0, "{plan}");
    assert_eq!(plan["unknown_m"], 0.0);
    let preview = call(&c, "preview_goal", goal.clone()).await.unwrap();
    assert_eq!(preview["accepted"], true, "{preview}");

    let sent = call(&c, "nav_goto_pose", goal).await.unwrap();
    assert_eq!(sent["state"], "Following");
    // Nothing moves until time runs.
    let before = call(&c, "robot_state", json!({})).await.unwrap();
    assert_eq!(before["pose"]["x"], -2.0);

    let mut status = Value::Null;
    for _ in 0..30 {
        let ran = call(&c, "step_sim", json!({ "seconds": 5.0 }))
            .await
            .unwrap();
        assert_eq!(ran["contacts"], 0, "{ran}");
        status = call(&c, "nav_status", json!({})).await.unwrap();
        if status["state"] != "Following" {
            break;
        }
    }
    assert_eq!(status["state"], "Succeeded", "{status}");
    let (x, y) = (
        status["pose"]["x"].as_f64().unwrap(),
        status["pose"]["y"].as_f64().unwrap(),
    );
    assert!((x - 2.0).hypot(y) < 0.5, "at ({x}, {y})");
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn a_goal_behind_a_wall_is_refused_and_nothing_moves() {
    let c = connect().await;
    call(&c, "load_map", json!({ "map": "wall" }))
        .await
        .unwrap();
    let goal = json!({ "x": 2.0, "y": 0.0 });
    let refused = call(&c, "nav_goto_pose", goal.clone()).await.unwrap_err();
    assert!(
        refused.contains("NoPath") && refused.contains("nothing moves"),
        "{refused}"
    );
    assert!(call(&c, "plan_path", goal.clone()).await.is_err());
    let preview = call(&c, "preview_goal", goal.clone()).await.unwrap();
    assert_eq!(preview["accepted"], false);
    assert_eq!(preview["refusal"]["name"], "NoPath");
    let clear = call(&c, "is_route_clear", goal).await.unwrap();
    assert_eq!(clear["clear"], false);

    // A refused goal is never sent: no goal is held.
    let status = call(&c, "nav_status", json!({})).await.unwrap();
    assert_eq!(status["state"], "Idle", "{status}");
    assert_eq!(status["blocked"], false);
    // No goal is held, so time does not run and the base has not moved.
    let ran = call(&c, "step_sim", json!({ "seconds": 10.0 }))
        .await
        .unwrap();
    assert_eq!(ran["ran_s"], 0.0);
    assert_eq!(ran["status"]["pose"]["x"], -2.0);
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn a_keepout_across_the_way_blocks_the_route_and_a_cancel_stops_the_base() {
    let c = connect().await;
    let goal = json!({ "x": 2.0, "y": 0.0 });
    call(&c, "nav_goto_pose", goal.clone()).await.unwrap();
    let clear = call(&c, "is_route_clear", json!({})).await.unwrap();
    assert_eq!(clear["clear"], true, "{clear}");

    call(
        &c,
        "set_keepouts",
        json!({ "circles": [{ "x": 0.0, "y": 0.0, "r": 1.5 }] }),
    )
    .await
    .unwrap();
    let clear = call(&c, "is_route_clear", json!({})).await.unwrap();
    assert_eq!(clear["clear"], false, "{clear}");
    assert!(clear["first_blocked"].is_array());
    let view = call(&c, "map_view", json!({ "radius_m": 3.0 }))
        .await
        .unwrap();
    assert!(view.as_str().unwrap().contains('#'), "{view}");

    call(&c, "step_sim", json!({ "seconds": 2.0 }))
        .await
        .unwrap();
    let cancelled = call(&c, "nav_cancel", json!({})).await.unwrap();
    assert_eq!(cancelled["state"], "Canceled");
    let rest = call(&c, "step_sim", json!({ "seconds": 1.0 }))
        .await
        .unwrap();
    let again = call(&c, "robot_state", json!({})).await.unwrap();
    assert_eq!(rest["status"]["pose"], again["pose"]);
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn the_tools_are_the_listed_ones_and_none_takes_a_velocity() {
    let c = connect().await;
    let mut names: Vec<String> = c
        .list_all_tools()
        .await
        .unwrap()
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    names.sort();
    let mut expected = [
        "load_map",
        "map_view",
        "robot_state",
        "plan_path",
        "preview_goal",
        "is_route_clear",
        "frontiers",
        "nearest_free",
        "set_keepouts",
        "nav_goto_pose",
        "nav_status",
        "nav_cancel",
        "step_sim",
        "places_list",
        "places_set",
        "places_remove",
        "places_load",
        "places_save",
        "nav_goto_place",
        "mission_start",
        "mission_status",
        "mission_cancel",
        "nav_blocked",
        "resolve_blocked",
        "speed_zones_set",
        "localization_status",
        "sim_set_slip",
    ];
    expected.sort();
    assert_eq!(names, expected);
    // No tool takes a velocity: no argument names a speed or a twist, bar a zone's limit.
    for tool in c.list_all_tools().await.unwrap() {
        let schema = serde_json::to_string(&tool.input_schema).unwrap();
        for word in ["\"v\"", "\"w\"", "\"cmd\"", "\"twist\"", "\"velocity\""] {
            assert!(!schema.contains(word), "{} takes {word}", tool.name);
        }
    }
    c.cancel().await.expect("the session closes");
}

/// The JSON a refusal carries, out of its tool error.
fn refusal_of(err: &str) -> Value {
    let json = err
        .split_once("nothing moves: ")
        .map(|(_, j)| j)
        .unwrap_or_else(|| panic!("not a refusal: {err}"));
    serde_json::from_str(json).expect("the refusal is JSON")
}

/// `step_sim` until `done` says so of the step's report, at most `steps` times.
async fn step_until(
    c: &Client,
    seconds: f64,
    steps: usize,
    done: impl Fn(&Value) -> bool,
) -> Value {
    let mut last = Value::Null;
    for _ in 0..steps {
        last = call(c, "step_sim", json!({ "seconds": seconds }))
            .await
            .unwrap();
        assert_eq!(last["contacts"], 0, "{last}");
        if done(&last) {
            break;
        }
    }
    last
}

#[tokio::test]
async fn a_place_is_named_listed_and_driven_to_by_name() {
    let c = connect().await;
    call(&c, "load_map", json!({ "map": "doorway" }))
        .await
        .unwrap();
    let desk = call(
        &c,
        "places_set",
        json!({ "name": "desk", "x": 2.0, "y": 0.5 }),
    )
    .await
    .unwrap();
    assert_eq!(
        (desk["name"].as_str(), desk["replaced"].as_bool()),
        (Some("desk"), Some(false))
    );
    let dock = call(&c, "places_set", json!({ "name": "dock" }))
        .await
        .unwrap();
    assert_eq!(
        (dock["x"].as_f64(), dock["y"].as_f64()),
        (Some(-2.0), Some(0.0))
    );
    let again = call(
        &c,
        "places_set",
        json!({ "name": "Desk", "x": 2.0, "y": 0.0 }),
    )
    .await
    .unwrap();
    assert_eq!(again["replaced"], true);
    let list = call(&c, "places_list", json!({})).await.unwrap();
    assert_eq!(list["places"].as_array().unwrap().len(), 2, "{list}");

    let unknown = call(&c, "nav_goto_place", json!({ "name": "sofa" }))
        .await
        .unwrap_err();
    assert!(
        unknown.contains("Desk") && unknown.contains("dock"),
        "{unknown}"
    );
    let sent = call(&c, "nav_goto_place", json!({ "name": "DESK" }))
        .await
        .unwrap();
    assert_eq!(sent["state"], "Following", "{sent}");
    let last = step_until(&c, 5.0, 30, |r| r["status"]["state"] != "Following").await;
    assert_eq!(last["status"]["state"], "Succeeded", "{last}");
    let (x, y) = (
        last["status"]["pose"]["x"].as_f64().unwrap(),
        last["status"]["pose"]["y"].as_f64().unwrap(),
    );
    assert!((x - 2.0).hypot(y) < 0.5, "at ({x}, {y})");
    assert_eq!(
        call(&c, "places_remove", json!({ "name": "dock" }))
            .await
            .unwrap()["removed"],
        true
    );
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn places_are_saved_and_loaded_through_a_file() {
    let dir = std::env::temp_dir().join(format!("places-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.clone();
    let c = connect_with(move |cmd| {
        cmd.env("NAV_MCP_DATA_DIR", &data);
    })
    .await;
    call(
        &c,
        "places_set",
        json!({ "name": "shelf", "x": 1.0, "y": -1.0, "yaw_deg": 90.0 }),
    )
    .await
    .unwrap();
    let path = "places.json";
    let saved = call(&c, "places_save", json!({ "path": path }))
        .await
        .unwrap();
    assert_eq!(saved["places"], 1);
    call(&c, "places_remove", json!({ "name": "shelf" }))
        .await
        .unwrap();
    let loaded = call(&c, "places_load", json!({ "path": path }))
        .await
        .unwrap();
    assert_eq!(loaded["places"], 1);
    let list = call(&c, "places_list", json!({})).await.unwrap();
    assert_eq!(list["places"][0]["yaw_deg"], 90.0, "{list}");
    let left: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
    assert_eq!(left.len(), 1, "no temporary file is left");
    std::fs::remove_dir_all(&dir).unwrap();
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn file_tools_take_only_bare_names_in_the_data_directory() {
    let dir = std::env::temp_dir().join(format!("data-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.clone();
    let c = connect_with(move |cmd| {
        cmd.env("NAV_MCP_DATA_DIR", &data);
    })
    .await;
    let outside = std::env::temp_dir().join(format!("outside-{}.json", std::process::id()));
    for bad in [
        outside.to_str().unwrap(),
        "../escape.json",
        "sub/places.json",
        ".hidden.json",
        "places.txt",
        "",
    ] {
        let err = call(&c, "places_save", json!({ "path": bad })).await;
        assert!(err.is_err(), "{bad:?} was accepted: {err:?}");
        assert!(
            call(&c, "places_load", json!({ "path": bad }))
                .await
                .is_err(),
            "{bad:?}"
        );
    }
    assert!(
        !outside.exists(),
        "nothing was written outside the data directory"
    );
    assert!(
        call(&c, "load_map", json!({ "map": "/etc/hostname.json" }))
            .await
            .is_err()
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, dir.join("link.json")).unwrap();
        let err = call(&c, "places_save", json!({ "path": "link.json" })).await;
        assert!(err.is_err(), "a link was followed: {err:?}");
        assert!(!outside.exists());
        // Nor is a link planted under the temporary file's name written through.
        let kept = std::env::temp_dir().join(format!("kept-{}.txt", std::process::id()));
        std::fs::write(&kept, "kept\n").unwrap();
        std::os::unix::fs::symlink(&kept, dir.join(".places.json.tmp")).unwrap();
        call(&c, "places_save", json!({ "path": "places.json" }))
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "kept\n");
        let saved = std::fs::symlink_metadata(dir.join("places.json")).unwrap();
        assert!(saved.file_type().is_file(), "the planted link was kept");
        std::fs::remove_file(&kept).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn file_tools_are_off_without_a_data_directory() {
    let c = connect().await;
    let err = call(&c, "places_save", json!({ "path": "places.json" }))
        .await
        .unwrap_err();
    assert!(err.contains("NAV_MCP_DATA_DIR"), "{err}");
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn a_goal_on_an_obstacle_is_refused_with_the_nearest_free_spot() {
    let c = connect().await;
    call(&c, "load_map", json!({ "map": "wall" }))
        .await
        .unwrap();
    let err = call(&c, "nav_goto_pose", json!({ "x": 0.0, "y": 1.0 }))
        .await
        .unwrap_err();
    let r = refusal_of(&err);
    assert_eq!(r["reason"], "occupied", "{r}");
    assert!(r["nearest_free"].is_array() && r["code"].is_null(), "{r}");
    let preview = call(&c, "preview_goal", json!({ "x": 0.0, "y": 1.0 }))
        .await
        .unwrap();
    assert_eq!(preview["refusal"]["reason"], "occupied");
    assert!(preview["nearest_free"].is_array(), "{preview}");
    let behind = refusal_of(
        &call(&c, "nav_goto_pose", json!({ "x": 2.0, "y": 0.0 }))
            .await
            .unwrap_err(),
    );
    assert_eq!(
        (
            behind["reason"].as_str(),
            behind["name"].as_str(),
            behind["code"].as_u64()
        ),
        (Some("plan_no_path"), Some("NoPath"), Some(5))
    );
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn a_wall_dropped_across_the_way_blocks_the_goal_until_it_is_answered() {
    let c = connect().await;
    call(&c, "load_map", json!({ "map": "doorway" }))
        .await
        .unwrap();
    assert_eq!(
        call(&c, "nav_blocked", json!({})).await.unwrap(),
        json!({ "blocked": false })
    );
    call(&c, "nav_goto_pose", json!({ "x": 2.0, "y": 0.0 }))
        .await
        .unwrap();
    call(&c, "step_sim", json!({ "seconds": 2.0 }))
        .await
        .unwrap();
    // A disc over the doorway: the only way through is shut.
    call(
        &c,
        "set_keepouts",
        json!({ "circles": [{ "x": 0.0, "y": 0.0, "r": 0.9 }] }),
    )
    .await
    .unwrap();
    let last = step_until(&c, 5.0, 24, |r| r["blocked"] == true).await;
    assert_eq!(last["blocked"], true, "{last}");
    assert_eq!(last["status"]["state"], "Blocked");
    let report = call(&c, "nav_blocked", json!({})).await.unwrap();
    assert_eq!(report["blocked"], true, "{report}");
    let choices: Vec<&str> = report["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["choice"].as_str().unwrap())
        .collect();
    assert_eq!(choices, ["reroute", "wait", "resume", "abandon"]);
    let seq = report["seq"].as_u64().unwrap();
    let stale = call(
        &c,
        "resolve_blocked",
        json!({ "seq": seq + 1, "choice": "abandon" }),
    )
    .await
    .unwrap_err();
    assert!(stale.contains("report in force"), "{stale}");
    assert!(
        call(
            &c,
            "resolve_blocked",
            json!({ "seq": seq, "choice": "push" })
        )
        .await
        .is_err()
    );
    let done = call(
        &c,
        "resolve_blocked",
        json!({ "seq": seq, "choice": "abandon" }),
    )
    .await
    .unwrap();
    assert_eq!(
        (done["state"].as_str(), done["abort_reason"].as_str()),
        (Some("Aborted"), Some("GivenUp")),
        "{done}"
    );
    c.cancel().await.expect("the session closes");
}

/// x after `seconds` toward (3, 0) from the empty room's start, and the step's report.
async fn drive_east(c: &Client, zones: Value, seconds: f64) -> (f64, Value) {
    call(c, "load_map", json!({ "map": "empty" }))
        .await
        .unwrap();
    call(c, "speed_zones_set", json!({ "zones": zones }))
        .await
        .unwrap();
    call(c, "nav_goto_pose", json!({ "x": 3.0, "y": 0.0 }))
        .await
        .unwrap();
    let r = call(c, "step_sim", json!({ "seconds": seconds }))
        .await
        .unwrap();
    (r["status"]["pose"]["x"].as_f64().unwrap(), r)
}

#[tokio::test]
async fn a_speed_zone_holds_the_base_to_its_limit() {
    let c = connect().await;
    let (free_x, free) = drive_east(&c, json!([]), 4.0).await;
    assert_eq!(free["limited"], 0, "{free}");
    let slow =
        json!([{ "polygon": [[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]], "v_max": 0.1 }]);
    let (slow_x, limited) = drive_east(&c, slow, 4.0).await;
    assert!(limited["limited"].as_u64().unwrap() > 0, "{limited}");
    assert!(
        slow_x + 2.0 <= 0.1 * 4.0 + 0.05,
        "at most 0.1 m/s: moved {}",
        slow_x + 2.0
    );
    assert!(slow_x < free_x - 0.3, "{slow_x} against {free_x}");
    let bad = call(
        &c,
        "speed_zones_set",
        json!({ "zones": [{ "polygon": [[0, 0], [1, 0], [1, 1]], "v_max": 0.0 }] }),
    )
    .await
    .unwrap_err();
    assert!(bad.contains("limit"), "{bad}");
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn a_two_leg_mission_ends_done_with_both_legs_reached() {
    let c = connect().await;
    call(
        &c,
        "places_set",
        json!({ "name": "door", "x": 0.0, "y": 0.0 }),
    )
    .await
    .unwrap();
    let started = call(
        &c,
        "mission_start",
        json!({ "legs": [{ "place": "door", "dwell_s": 1.0 }, { "x": 1.5, "y": 1.0, "yaw_deg": 90.0 }] }),
    )
    .await
    .unwrap();
    assert_eq!(
        (started["legs"].as_u64(), started["first"]["label"].as_str()),
        (Some(2), Some("door"))
    );
    let last = step_until(&c, 5.0, 40, |r| {
        r["mission"]["phase"] != "driving" && r["mission"]["phase"] != "dwelling"
    })
    .await;
    assert_eq!(last["mission"]["phase"], "done", "{last}");
    let status = call(&c, "mission_status", json!({})).await.unwrap();
    let ends: Vec<(&str, &str)> = status["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r["label"].as_str().unwrap(), r["end"].as_str().unwrap()))
        .collect();
    assert_eq!(
        ends,
        [("door", "reached"), ("(1.5, 1)", "reached")],
        "{status}"
    );
    let refused = call(
        &c,
        "mission_start",
        json!({ "legs": [{ "x": 9.0, "y": 0.0 }] }),
    )
    .await
    .unwrap_err();
    assert!(refused.contains("off_map"), "{refused}");
    let legs: Vec<Value> = (0..25).map(|_| json!({ "place": "door" })).collect();
    let too_many = call(&c, "mission_start", json!({ "legs": legs }))
        .await
        .unwrap_err();
    assert!(too_many.contains("more than 24"), "{too_many}");
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn a_goal_refused_while_a_mission_dwells_ends_the_mission() {
    let c = connect().await;
    call(
        &c,
        "mission_start",
        json!({ "legs": [{ "x": 0.0, "y": 0.0, "dwell_s": 30.0 }, { "x": 1.5, "y": 1.0, "yaw_deg": 90.0 }] }),
    )
    .await
    .unwrap();
    let last = step_until(&c, 1.0, 20, |r| r["mission"]["phase"] == "dwelling").await;
    assert_eq!(last["mission"]["phase"], "dwelling", "{last}");
    // No goal is held while it dwells; the refusal still ends the mission, so its next leg
    // never drives off.
    let refused = call(&c, "nav_goto_pose", json!({ "x": 9.0, "y": 0.0 }))
        .await
        .unwrap_err();
    assert!(refused.contains("off_map"), "{refused}");
    let status = call(&c, "mission_status", json!({})).await.unwrap();
    assert_eq!(status["phase"], "canceled", "{status}");
    let ran = call(&c, "step_sim", json!({ "seconds": 10.0 }))
        .await
        .unwrap();
    assert_eq!(ran["ran_s"], 0.0, "{ran}");
    c.cancel().await.expect("the session closes");
}

#[tokio::test]
async fn scans_keep_a_slipping_base_localised_in_the_two_rooms() {
    let c = connect().await;
    let before = call(&c, "localization_status", json!({})).await.unwrap();
    assert_eq!(before["enabled"], false, "{before}");
    let refused = call(&c, "sim_set_slip", json!({ "w_gain": 0.1 }))
        .await
        .unwrap_err();
    assert!(refused.contains("cannot be localised"), "{refused}");
    assert_eq!(
        call(&c, "localization_status", json!({})).await.unwrap()["enabled"],
        false,
        "a refusal changes nothing"
    );

    call(&c, "load_map", json!({ "map": "rooms" }))
        .await
        .unwrap();
    // A gain past the bound would run the believed pose off any grid within a tick.
    let huge = call(&c, "sim_set_slip", json!({ "v_gain": 1e300 }))
        .await
        .unwrap_err();
    assert!(huge.contains("v_gain"), "{huge}");
    let set = call(&c, "sim_set_slip", json!({ "w_gain": 0.1 }))
        .await
        .unwrap();
    assert_eq!(set["localize"], true);
    // 2 m with a turn in it, from (-2.5, -2) facing +y.
    call(
        &c,
        "nav_goto_pose",
        json!({ "x": -1.0, "y": -0.6, "yaw_deg": 0.0 }),
    )
    .await
    .unwrap();
    let last = step_until(&c, 5.0, 24, |r| r["status"]["state"] != "Following").await;
    assert_eq!(last["status"]["state"], "Succeeded", "{last}");
    let l = call(&c, "localization_status", json!({})).await.unwrap();
    assert_eq!(
        (l["enabled"].as_bool(), l["quality"].as_str()),
        (Some(true), Some("tracking")),
        "{l}"
    );
    assert!(l["adopted"].as_u64().unwrap() > 0, "{l}");
    assert!(l["error_m"].as_f64().unwrap() < 0.15, "{l}");
    c.cancel().await.expect("the session closes");
}
