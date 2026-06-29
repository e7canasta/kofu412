// mana-ingest/src/rtsp/h264.rs — H.264 bitstream inspection
// =======================================================================
// Scans for Annex-B start codes (0x00 0x00 0x01 or 0x00 0x00 0x00 0x01)
// followed by NAL unit type 5 (IDR slice). This works for the byte-stream
// format that retina delivers from RTSP.
//
// Does NOT handle AVCC / mp4-style length-prefixed NALUs — those use a
// different framing and this scanner would silently miss all NAL units.
// If you switch the ingest pipeline to a non-Annex-B source, replace this
// with ffmpeg packet flags (packet.is_key()) or an AVCC parser.

/// Returns true if `data` contains an IDR (keyframe) NAL unit.
pub(crate) fn contains_idr(data: &[u8]) -> bool {
    let len = data.len();
    let mut i = 0;
    let mut nal_count = 0;
    while i + 3 < len && nal_count < 12 {
        if data[i] == 0x00 && data[i + 1] == 0x00 {
            if data[i + 2] == 0x01 {
                let nal = data[i + 3] & 0x1F;
                if nal == 5 {
                    return true;
                }
                i += 4;
                nal_count += 1;
            } else if i + 4 < len && data[i + 2] == 0x00 && data[i + 3] == 0x01 {
                let nal = data[i + 4] & 0x1F;
                if nal == 5 {
                    return true;
                }
                i += 5;
                nal_count += 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_idr_detects_type_5() {
        let data = [0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00];
        assert!(contains_idr(&data));
    }

    #[test]
    fn contains_idr_rejects_type_1() {
        let data = [0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x00, 0x00];
        assert!(!contains_idr(&data));
    }

    #[test]
    fn contains_idr_3byte_start_code() {
        let data = [0x00, 0x00, 0x01, 0x65, 0x88];
        assert!(contains_idr(&data));
    }

    #[test]
    fn contains_idr_empty_and_short() {
        assert!(!contains_idr(&[]));
        assert!(!contains_idr(&[0x00, 0x00, 0x00]));
    }
}
