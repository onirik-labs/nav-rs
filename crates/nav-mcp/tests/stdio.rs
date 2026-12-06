//! The server over stdio, as an agent meets it: a child process and an rmcp client.

use rmcp::model::CallToolRequestParams;
use rmcp::service::RunningService;
use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
use rmcp::{RoleClient, ServiceExt};
use serde_json::{Value, json};
use tokio::process::Command;

type Client = RunningService<RoleClient, ()>;

async fn connect() -> Client {
    let transport =
        TokioChildProcess::new(Command::new(env!("CARGO_BIN_EXE_nav-mcp")).configure(|_| {}))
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

    let status = call(&c, "nav_status", json!({})).await.unwrap();
    assert_eq!(
        (status["state"].as_str(), status["abort_reason"].as_str()),
        (Some("Aborted"), Some("NoPath"))
    );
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
    ];
    expected.sort();
    assert_eq!(names, expected);
    c.cancel().await.expect("the session closes");
}
