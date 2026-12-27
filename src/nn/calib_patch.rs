//! Embedded `CFLW` v1 fp16 calibration patch archives for `BoundaryNet` v5
//! (RNA/Joint, nascent, and nascent-fragment modes) and `PathScorerNet` v9.

pub(crate) static BOUNDARY_PATCH_MAIN_BYTES: &[u8] =
    include_bytes!("../../weights/boundary_patch_main.bin");
pub(crate) static BOUNDARY_PATCH_NASC_BYTES: &[u8] =
    include_bytes!("../../weights/boundary_patch_nasc.bin");
pub(crate) static BOUNDARY_PATCH_NASC_FRAG_BYTES: &[u8] =
    include_bytes!("../../weights/boundary_patch_nasc_frag.bin");
pub(crate) static SCORER_PATCH_BYTES: &[u8] = include_bytes!("../../weights/scorer_patch.bin");
