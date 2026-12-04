use std::collections::BTreeMap;

use fastnat_core::{
    apply_calibrated_g2p, chrf_pp_score, fit_calibrated_g2p, normalize_to_sca, CorpusMode, FastNat,
    FitOptions, PickBestMode, PickBestOptions, LATEST_VERSION, SUPPORTED_VERSIONS,
};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

fn to_js_err(msg: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsFitOptions {
    version: Option<String>,
    mode: Option<String>,
    index_cap: Option<usize>,
    disable_index_cap: Option<bool>,
    max_cal: Option<usize>,
    g2p_map: Option<BTreeMap<String, String>>,
    seed: Option<u64>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsPickBestOptions {
    mode: Option<String>,
    nat_weight: Option<f64>,
    mbr_margin: Option<f64>,
}

fn parse_mode(s: Option<&str>) -> Result<CorpusMode, String> {
    match s.unwrap_or("orthographic") {
        "orthographic" => Ok(CorpusMode::Orthographic),
        "phonetic_sca" | "phoneticSca" => Ok(CorpusMode::PhoneticSca),
        "phonetic_g2p" | "phoneticG2p" => Ok(CorpusMode::PhoneticG2p),
        other => Err(format!(
            "Unknown FastNat corpus mode '{other}'. Expected 'orthographic', 'phonetic_sca', or 'phonetic_g2p'."
        )),
    }
}

fn parse_pick_mode(s: Option<&str>) -> Result<PickBestMode, String> {
    match s.unwrap_or("mbr_gated") {
        "mbr_gated" | "mbrGated" => Ok(PickBestMode::MbrGated),
        "mbr_blend" | "mbrBlend" => Ok(PickBestMode::MbrBlend),
        "naturalness_only" | "naturalnessOnly" => Ok(PickBestMode::NaturalnessOnly),
        other => Err(format!(
            "Unknown pickBest mode '{other}'. Expected 'mbr_gated', 'mbr_blend', or 'naturalness_only'."
        )),
    }
}

#[wasm_bindgen(js_name = latestVersion)]
pub fn latest_version() -> String {
    LATEST_VERSION.to_string()
}

#[wasm_bindgen(js_name = supportedVersions)]
pub fn supported_versions() -> JsValue {
    serde_wasm_bindgen::to_value(SUPPORTED_VERSIONS).unwrap_or(JsValue::NULL)
}

#[wasm_bindgen(js_name = chrfPP)]
pub fn chrf_pp(hyp: &str, reference: &str) -> f64 {
    chrf_pp_score(hyp, reference)
}

#[wasm_bindgen(js_name = toScaStream)]
pub fn to_sca_stream(text: &str, keep_spaces: Option<bool>) -> String {
    normalize_to_sca(text, keep_spaces.unwrap_or(false))
}

#[wasm_bindgen(js_name = learnCalibratedG2P)]
pub fn learn_calibrated_g2p(
    written_js: JsValue,
    asr_ipa_js: JsValue,
) -> Result<JsValue, JsValue> {
    let written: Vec<String> = serde_wasm_bindgen::from_value(written_js).map_err(to_js_err)?;
    let ipa: Vec<String> = serde_wasm_bindgen::from_value(asr_ipa_js).map_err(to_js_err)?;
    let w_refs: Vec<&str> = written.iter().map(|s| s.as_str()).collect();
    let i_refs: Vec<&str> = ipa.iter().map(|s| s.as_str()).collect();
    let map = fit_calibrated_g2p(&w_refs, &i_refs);
    serde_wasm_bindgen::to_value(&map).map_err(to_js_err)
}

#[wasm_bindgen(js_name = applyG2P)]
pub fn apply_g2p(text: &str, g2p_map_js: JsValue) -> Result<String, JsValue> {
    let map: BTreeMap<String, String> =
        serde_wasm_bindgen::from_value(g2p_map_js).map_err(to_js_err)?;
    Ok(apply_calibrated_g2p(text, &map))
}

#[wasm_bindgen(js_name = peekSerializedVersion)]
pub fn peek_serialized_version(bytes: &[u8]) -> Result<String, JsValue> {
    FastNat::peek_serialized_version(bytes).map_err(to_js_err)
}

#[wasm_bindgen]
pub struct WasmFastNat {
    inner: FastNat,
}

#[wasm_bindgen]
impl WasmFastNat {
    #[wasm_bindgen(constructor)]
    pub fn fit(texts_js: JsValue, options_js: JsValue) -> Result<WasmFastNat, JsValue> {
        let texts: Vec<String> = serde_wasm_bindgen::from_value(texts_js).map_err(to_js_err)?;
        let js_opts: JsFitOptions = if options_js.is_undefined() || options_js.is_null() {
            JsFitOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options_js).map_err(to_js_err)?
        };
        let def = FitOptions::default();
        let mode = parse_mode(js_opts.mode.as_deref()).map_err(to_js_err)?;
        let index_cap = if js_opts.disable_index_cap.unwrap_or(false) {
            None
        } else {
            js_opts.index_cap.or(def.index_cap)
        };
        let opts = FitOptions {
            version: js_opts.version.unwrap_or(def.version),
            mode,
            index_cap,
            max_cal: js_opts.max_cal.unwrap_or(def.max_cal),
            g2p_map: js_opts.g2p_map,
            seed: js_opts.seed.unwrap_or(def.seed),
        };
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let inner = FastNat::fit(&refs, &opts).map_err(to_js_err)?;
        Ok(WasmFastNat { inner })
    }

    #[wasm_bindgen(js_name = deserialize)]
    pub fn deserialize(bytes: &[u8], version: Option<String>) -> Result<WasmFastNat, JsValue> {
        let ver = version.as_deref().unwrap_or("latest");
        let inner = FastNat::deserialize(bytes, ver).map_err(to_js_err)?;
        Ok(WasmFastNat { inner })
    }

    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        self.inner.engine_version().to_string()
    }

    #[wasm_bindgen(getter, js_name = corpusSize)]
    pub fn corpus_size(&self) -> usize {
        self.inner.corpus_size()
    }

    #[wasm_bindgen(js_name = serialize)]
    pub fn serialize(&self) -> Result<Vec<u8>, JsValue> {
        self.inner.serialize().map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = score)]
    pub fn score(&self, text: &str) -> Result<JsValue, JsValue> {
        let out = self.inner.score(text);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = scoreBatch)]
    pub fn score_batch(&self, candidates_js: JsValue) -> Result<JsValue, JsValue> {
        let cands: Vec<String> = serde_wasm_bindgen::from_value(candidates_js).map_err(to_js_err)?;
        let refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
        let out = self.inner.score_batch(&refs);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = localizeSpans)]
    pub fn localize_spans(&self, text: &str) -> Result<JsValue, JsValue> {
        let out = self.inner.localize_spans(text);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = pickBest)]
    pub fn pick_best(
        &self,
        candidates_js: JsValue,
        options_js: JsValue,
    ) -> Result<JsValue, JsValue> {
        let cands: Vec<String> = serde_wasm_bindgen::from_value(candidates_js).map_err(to_js_err)?;
        let js_opts: JsPickBestOptions = if options_js.is_undefined() || options_js.is_null() {
            JsPickBestOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options_js).map_err(to_js_err)?
        };
        let def = PickBestOptions::default();
        let mode = parse_pick_mode(js_opts.mode.as_deref()).map_err(to_js_err)?;
        let opts = PickBestOptions {
            mode,
            nat_weight: js_opts.nat_weight.unwrap_or(def.nat_weight),
            mbr_margin: js_opts.mbr_margin.unwrap_or(def.mbr_margin),
        };
        let refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
        let out = self.inner.pick_best(&refs, &opts);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = scorePassage)]
    pub fn score_passage(&self, lines_js: JsValue) -> Result<JsValue, JsValue> {
        let lines: Vec<String> = serde_wasm_bindgen::from_value(lines_js).map_err(to_js_err)?;
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let out = self.inner.score_passage(&refs);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }
}
