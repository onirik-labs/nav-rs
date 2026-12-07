//! The two file formats: an animated GIF of delta frames, and an indexed PNG with stored
//! (uncompressed) deflate blocks, which needs no compression dependency.

use crate::palette::{CLEAR, PALETTE};

/// An animated GIF written frame by frame. Every frame after the first is the bounding box of the
/// pixels that changed, the unchanged ones inside it transparent (index 0). The last frame pushed
/// is held for the delay given to [`Gif::finish`].
pub struct Gif {
    enc: gif::Encoder<Vec<u8>>,
    width: usize,
    height: usize,
    prev: Option<Vec<u8>>,
    pending: Option<(Vec<u8>, u16)>,
    frames: usize,
}

impl Gif {
    pub fn new(width: usize, height: usize) -> Self {
        let flat: Vec<u8> = PALETTE.concat();
        let w = u16::try_from(width).expect("width fits a GIF");
        let h = u16::try_from(height).expect("height fits a GIF");
        let mut enc = gif::Encoder::new(Vec::new(), w, h, &flat).expect("GIF header");
        enc.set_repeat(gif::Repeat::Infinite).expect("GIF loop");
        Self {
            enc,
            width,
            height,
            prev: None,
            pending: None,
            frames: 0,
        }
    }

    /// One frame of palette indices, shown for `delay` hundredths of a second.
    pub fn push(&mut self, px: &[u8], delay: u16) {
        assert_eq!(px.len(), self.width * self.height, "frame size");
        assert!(
            !px.contains(&CLEAR),
            "index 0 is the delta frames' transparent colour: never draw it"
        );
        if let Some((frame, delay)) = self.pending.take() {
            self.write(frame, delay);
        }
        self.pending = Some((px.to_vec(), delay));
    }

    /// The bytes, the last frame held `hold` hundredths of a second; and the frame count.
    pub fn finish(mut self, hold: u16) -> (Vec<u8>, usize) {
        if let Some((frame, _)) = self.pending.take() {
            self.write(frame, hold);
        }
        let frames = self.frames;
        (self.enc.into_inner().expect("GIF trailer"), frames)
    }

    fn write(&mut self, px: Vec<u8>, delay: u16) {
        let (w, h) = (self.width, self.height);
        let frame = match &self.prev {
            None => gif::Frame {
                width: w as u16,
                height: h as u16,
                buffer: px.as_slice().into(),
                delay,
                ..gif::Frame::default()
            },
            Some(prev) => {
                let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
                for y in 0..h {
                    for x in 0..w {
                        if px[y * w + x] != prev[y * w + x] {
                            x0 = x0.min(x);
                            y0 = y0.min(y);
                            x1 = x1.max(x);
                            y1 = y1.max(y);
                        }
                    }
                }
                if x1 < x0 {
                    // Nothing changed: one transparent pixel keeps the timing.
                    (x0, y0, x1, y1) = (0, 0, 0, 0);
                }
                let mut buf = Vec::with_capacity((x1 - x0 + 1) * (y1 - y0 + 1));
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let i = y * w + x;
                        buf.push(if px[i] == prev[i] { CLEAR } else { px[i] });
                    }
                }
                gif::Frame {
                    left: x0 as u16,
                    top: y0 as u16,
                    width: (x1 - x0 + 1) as u16,
                    height: (y1 - y0 + 1) as u16,
                    buffer: buf.into(),
                    delay,
                    transparent: Some(CLEAR),
                    dispose: gif::DisposalMethod::Keep,
                    ..gif::Frame::default()
                }
            }
        };
        self.enc.write_frame(&frame).expect("GIF frame");
        self.prev = Some(px);
        self.frames += 1;
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in bytes {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// A PNG chunk: length, type, data, CRC-32 of type and data.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let at = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[at..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// An 8-bit indexed PNG of `indices` (row-major, top row first) in [`PALETTE`].
pub fn write_png(width: usize, height: usize, indices: &[u8]) -> Vec<u8> {
    assert_eq!(indices.len(), width * height, "image size");
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 3, 0, 0, 0]); // 8 bits, indexed, deflate, filter 0, no interlace
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"PLTE", &PALETTE.concat());
    // Each row: filter byte 0, then the indices.
    let mut raw = Vec::with_capacity(indices.len() + height);
    for row in indices.chunks_exact(width) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    // A zlib stream of stored deflate blocks.
    let mut z = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65_535).peekable();
    while let Some(block) = blocks.next() {
        z.push(u8::from(blocks.peek().is_none()));
        z.extend_from_slice(&(block.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums_match_their_references() {
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn png_has_the_predicted_layout() {
        let (w, h) = (300, 250);
        let px: Vec<u8> = (0..w * h).map(|i| (i % 27) as u8).collect();
        let png = write_png(w, h, &px);
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let raw = (w + 1) * h;
        let blocks = raw.div_ceil(65_535);
        let idat = 2 + blocks * 5 + raw + 4;
        // signature, IHDR, PLTE, IDAT, IEND: each chunk 12 bytes beside its data
        assert_eq!(png.len(), 8 + (12 + 13) + (12 + 96) + (12 + idat) + 12);
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    /// Decode what the writer wrote, composite the delta frames, and get every frame back.
    #[test]
    fn delta_gif_round_trips() {
        let (w, h) = (23, 17);
        let mut frames = Vec::new();
        let mut px = vec![1u8; w * h];
        frames.push(px.clone());
        for k in 0..6 {
            if k != 3 {
                // frame 4 repeats frame 3: the one-pixel case. Otherwise a small patch away
                // from the edges changes, so every delta frame has an offset.
                for y in 2 + k..6 + k {
                    for x in 3 + 2 * k..8 + 2 * k {
                        px[y * w + x] = 2 + ((x + y + k) % 20) as u8;
                    }
                }
            }
            frames.push(px.clone());
        }
        let mut gif = Gif::new(w, h);
        for f in &frames {
            gif.push(f, 5);
        }
        let (bytes, n) = gif.finish(100);
        assert_eq!(n, frames.len());

        let mut opts = gif::DecodeOptions::new();
        opts.set_color_output(gif::ColorOutput::Indexed);
        let mut dec = opts.read_info(bytes.as_slice()).expect("decodes");
        let mut screen = vec![0u8; w * h];
        let mut got = Vec::new();
        let mut delays = Vec::new();
        while let Some(f) = dec.read_next_frame().expect("frame") {
            // A delta frame is drawn over the screen as it stands: never cleared after.
            assert_eq!(f.dispose, gif::DisposalMethod::Keep);
            for y in 0..usize::from(f.height) {
                for x in 0..usize::from(f.width) {
                    let v = f.buffer[y * usize::from(f.width) + x];
                    if Some(v) != f.transparent {
                        screen[(usize::from(f.top) + y) * w + usize::from(f.left) + x] = v;
                    }
                }
            }
            got.push(screen.clone());
            delays.push(f.delay);
        }
        assert_eq!(got, frames);
        assert_eq!(delays.last(), Some(&100));
        assert!(delays[..delays.len() - 1].iter().all(|&d| d == 5));
    }

    #[test]
    #[should_panic(expected = "transparent")]
    fn index_zero_is_refused() {
        Gif::new(2, 2).push(&[1, 0, 1, 1], 5);
    }
}
