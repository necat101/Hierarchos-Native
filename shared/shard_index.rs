//! Authoritative duplicate-aware reader for `model.safetensors.index.json`.
//!
//! `serde_json::Value` maps keep only the last value of a duplicate object key.
//! A shard index that defines the top-level `weight_map` twice, or lists one
//! tensor twice, is ambiguous: whichever mapping a parser keeps would silently
//! decide which shard a tensor comes from. This reader uses the serde
//! `MapAccess` visitor so every key is decoded (JSON escapes included) into the
//! same key space, and rejects the ambiguity before model selection:
//!
//! - duplicate top-level `weight_map` members,
//! - duplicate tensor names in `weight_map` (also across duplicate objects),
//! - a missing `weight_map` member or a non-object `weight_map`,
//! - a non-string shard target,
//! - malformed JSON.
//!
//! Unrelated top-level metadata keeps ordinary serde_json value semantics and
//! still has to be well-formed JSON.
//!
//! This is the one authoritative structural reader. It is included at the crate
//! root by `hierarchos-android/native/src/lib.rs` (Android local model
//! admission) and `hierarchos-gui/src/studio/main.rs` (Desktop local model
//! admission and HF acquisition planning through `shared/hf_acquisition.rs`).
//! Each consumer keeps its own target policy, filesystem inventory and payload
//! integrity checks.

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

struct WeightMap(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for WeightMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WeightMapVisitor;
        impl<'de> Visitor<'de> for WeightMapVisitor {
            type Value = WeightMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a weight_map object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut tensors = BTreeSet::new();
                let mut map = BTreeMap::new();
                while let Some(tensor) = access.next_key::<String>()? {
                    if !tensors.insert(tensor.clone()) {
                        return Err(de::Error::custom(format!(
                            "Duplicate tensor definition in model.safetensors.index.json: '{tensor}'"
                        )));
                    }
                    let Value::String(target) = access.next_value::<Value>()? else {
                        return Err(de::Error::custom(format!(
                            "Invalid shard target in model.safetensors.index.json: '{tensor}'"
                        )));
                    };
                    map.insert(tensor, target);
                }
                Ok(WeightMap(map))
            }
        }
        deserializer.deserialize_any(WeightMapVisitor)
    }
}

struct Index(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for Index {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct IndexVisitor;
        impl<'de> Visitor<'de> for IndexVisitor {
            type Value = Index;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a shard index JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut weight_map: Option<BTreeMap<String, String>> = None;
                while let Some(key) = access.next_key::<String>()? {
                    if key == "weight_map" {
                        if weight_map.is_some() {
                            return Err(de::Error::custom(
                                "Duplicate top-level weight_map object in model.safetensors.index.json",
                            ));
                        }
                        weight_map = Some(access.next_value::<WeightMap>()?.0);
                    } else {
                        // Unrelated top-level metadata is not part of admission.
                        access.next_value::<Value>()?;
                    }
                }
                match weight_map {
                    Some(map) => Ok(Index(map)),
                    None => Err(de::Error::custom(
                        "model.safetensors.index.json has no weight_map object",
                    )),
                }
            }
        }
        deserializer.deserialize_any(IndexVisitor)
    }
}

/// Parse `model.safetensors.index.json` bytes and return its `weight_map` as
/// typed decoded tensor names mapped to shard target strings. Fails closed on
/// malformed JSON, a missing or duplicate top-level `weight_map`, a non-object
/// `weight_map`, a non-string target and duplicate tensor names (decoded keys).
/// An empty object is a valid structural `weight_map` shape here; admission
/// consumers use [`parse_weight_map_non_empty`] for the shared inventory
/// invariant.
pub(crate) fn parse_weight_map(index_bytes: &[u8]) -> Result<BTreeMap<String, String>, String> {
    let Index(map) = serde_json::from_slice(index_bytes).map_err(|error| {
        match error.classify() {
            // Visitor errors (duplicates, missing/non-object weight_map, wrong
            // target type) carry their own message; syntax/EOF/trailing-data
            // errors keep the established admission message.
            serde_json::error::Category::Data => error.to_string(),
            _ => "Invalid shard index JSON".to_owned(),
        }
    })?;
    Ok(map)
}

/// Shared admission layer: structural parse plus the non-empty `weight_map`
/// invariant. Android local admission, Desktop `weight_layout` and Hugging Face
/// acquisition planning all call this function, so the empty-inventory contract
/// has one authoritative implementation in this module. Each consumer keeps
/// its own shard-path policy, filesystem inventory and payload integrity
/// checks; this function imposes no model-size or architecture limit and
/// preserves unrelated metadata semantics through [`parse_weight_map`].
pub(crate) fn parse_weight_map_non_empty(
    index_bytes: &[u8],
) -> Result<BTreeMap<String, String>, String> {
    let map = parse_weight_map(index_bytes)?;
    if map.is_empty() {
        return Err("model.safetensors.index.json has an empty weight_map".to_owned());
    }
    Ok(map)
}

/// Pinned golden fixture-ID inventory for `shard_index_fixtures.json`.
/// Adding, removing or renaming a fixture requires an explicit update of this
/// list, the exact-count assertion and the review record. Difficult cases are
/// kept, never silently dropped.
pub(crate) const GOLDEN_CASE_IDS: [&str; 15] = [
    "sharded",
    "validmeta",
    "duplicate",
    "dupobj",
    "distdup",
    "conflictdup",
    "escdup",
    "badjson",
    "nonobjmap",
    "badvalue",
    "nomap",
    "nested",
    "unsafe",
    "empty_map",
    "escaped_valid",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn shard_err(text: &str) -> String {
        match parse_weight_map(text.as_bytes()) {
            Ok(_) => panic!("invalid shard index accepted: {text}"),
            Err(error) => error,
        }
    }

    #[test]
    fn accepts_valid_ordinary_weight_map() {
        let map = parse_weight_map(
            br#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"}}"#,
        )
        .expect("valid weight_map");
        assert_eq!(map.len(), 2);
        assert_eq!(map["a.weight"], "model-00001-of-00002.safetensors");
        assert_eq!(map["b.weight"], "model-00002-of-00002.safetensors");
    }

    #[test]
    fn rejects_duplicate_tensor_key_within_one_weight_map() {
        let error = shard_err(
            r#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors", "a.weight": "model-00002-of-00002.safetensors"}}"#,
        );
        assert!(error.contains("Duplicate tensor definition"), "{error}");
        assert!(error.contains("a.weight"), "{error}");
    }

    #[test]
    fn rejects_duplicate_top_level_weight_map_objects() {
        let error = shard_err(
            r#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors"}, "weight_map": {"b.weight": "model-00002-of-00002.safetensors"}}"#,
        );
        assert!(error.contains("Duplicate top-level weight_map"), "{error}");
    }

    #[test]
    fn rejects_tensor_distributed_across_duplicate_weight_map_objects() {
        let error = shard_err(
            r#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors"}, "weight_map": {"a.weight": "model-00002-of-00002.safetensors"}}"#,
        );
        assert!(error.contains("Duplicate top-level weight_map"), "{error}");
    }

    #[test]
    fn rejects_conflicting_mappings_across_duplicate_weight_map_objects() {
        let error = shard_err(
            r#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00001-of-00002.safetensors"}, "weight_map": {"a.weight": "model-00002-of-00002.safetensors"}}"#,
        );
        assert!(error.contains("Duplicate top-level weight_map"), "{error}");
    }

    #[test]
    fn rejects_duplicate_keys_through_json_escapes() {
        // \u002e is '.' and \u005f is '_': the decoded keys collide.
        let error = shard_err(
            r#"{"weight_map": {"lm_head.weight": "model-00002-of-00002.safetensors", "lm_head\u002eweight": "model-00001-of-00002.safetensors"}}"#,
        );
        assert!(error.contains("Duplicate tensor definition"), "{error}");
        assert!(error.contains("lm_head.weight"), "{error}");
        let error = shard_err(
            r#"{"weight\u005fmap": {"a.weight": "model-00001-of-00002.safetensors"}, "weight_map": {"b.weight": "model-00002-of-00002.safetensors"}}"#,
        );
        assert!(error.contains("Duplicate top-level weight_map"), "{error}");
    }

    #[test]
    fn rejects_malformed_json() {
        for text in [
            r#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors""#,
            r#"{"weight_map": }"#,
            r#"{"weight_map": {"a.weight": "model-00001-of-00002.safetensors"}} trailing"#,
            "",
        ] {
            let error = shard_err(text);
            assert!(error.contains("Invalid shard index JSON"), "{text}: {error}");
        }
    }

    #[test]
    fn rejects_non_object_weight_map() {
        for text in [
            r#"{"weight_map": ["model-00001-of-00002.safetensors"]}"#,
            r#"{"weight_map": "model-00001-of-00002.safetensors"}"#,
            r#"{"weight_map": null}"#,
            r#"{"weight_map": 4}"#,
        ] {
            shard_err(text);
        }
        shard_err("[]");
    }

    #[test]
    fn rejects_invalid_mapping_value_type() {
        for text in [
            r#"{"weight_map": {"a.weight": 7}}"#,
            r#"{"weight_map": {"a.weight": {"shard": "model-00001-of-00002.safetensors"}}}"#,
            r#"{"weight_map": {"a.weight": ["model-00001-of-00002.safetensors"]}}"#,
            r#"{"weight_map": {"a.weight": null}}"#,
        ] {
            let error = shard_err(text);
            assert!(error.contains("Invalid shard target"), "{text}: {error}");
        }
    }

    #[test]
    fn rejects_missing_weight_map() {
        for text in [r#"{"metadata": {"format": "pt"}}"#, "{}"] {
            let error = shard_err(text);
            assert!(error.contains("no weight_map object"), "{text}: {error}");
        }
    }

    #[test]
    fn accepts_valid_unrelated_metadata() {
        let map = parse_weight_map(
            br#"{"metadata": {"total_size": 4131280, "format": "pt", "note": "weight_map"}, "weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"}}"#,
        )
        .expect("valid metadata plus weight_map");
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn structural_reader_accepts_empty_weight_map_shape() {
        // Empty object is a valid JSON weight_map shape at the structural
        // layer; the shared admission layer owns the non-empty invariant.
        let map = parse_weight_map(br#"{"weight_map": {}}"#).expect("empty object parses");
        assert!(map.is_empty());
    }

    #[test]
    fn shared_admission_rejects_empty_weight_map() {
        // Explicit empty-map control: every production consumer calls this
        // shared function, so one rejection covers Android, Desktop and HF.
        let error = parse_weight_map_non_empty(br#"{"weight_map": {}}"#)
            .expect_err("empty weight_map must be rejected");
        assert!(error.contains("empty weight_map"), "{error}");
        let with_metadata = br#"{"metadata": {"total_size": 0}, "weight_map": {}}"#;
        assert!(parse_weight_map_non_empty(with_metadata).is_err());
        // A non-empty map with unusual content still passes the shared
        // admission layer; consumer path policies reject unsafe targets.
        let non_empty = br#"{"weight_map": {"": ""}}"#;
        assert!(parse_weight_map_non_empty(non_empty).is_ok());
    }

    #[test]
    fn golden_fixture_inventory_matches_pinned_contract() {
        let inventory: Value = serde_json::from_str(include_str!("shard_index_fixtures.json"))
            .expect("golden fixture inventory parses");
        assert_eq!(inventory["schema"], "hierarchos-shard-index-fixtures-v1");
        let cases = inventory["cases"].as_array().expect("cases array");
        // Exact cardinality and pinned fixture-ID inventory: deleting or
        // renaming a difficult case fails here until the contract is updated
        // deliberately.
        assert_eq!(cases.len(), GOLDEN_CASE_IDS.len());
        let names: Vec<&str> = cases
            .iter()
            .map(|case| case["name"].as_str().expect("case name"))
            .collect();
        assert_eq!(names, GOLDEN_CASE_IDS.to_vec());
        let mut unique = std::collections::BTreeSet::new();
        let mut fixtures = std::collections::BTreeSet::new();
        for case in cases {
            let name = case["name"].as_str().expect("case name");
            assert!(unique.insert(name), "duplicate fixture id {name}");
            if let Some(fixture) = case["fixture"].as_str() {
                assert!(
                    fixtures.insert(fixture),
                    "duplicate staged fixture identifier {fixture}"
                );
            } else {
                assert!(
                    case["fixture"].is_null(),
                    "case {name}: fixture must be string or null"
                );
            }
            let text = case["index_text"].as_str().expect("case index text");
            assert!(!text.is_empty(), "case {name}: empty index text");
            for column in [
                "structural",
                "desktop_weight_layout",
                "hf_planning",
                "android_admission",
            ] {
                let value = case[column]
                    .as_str()
                    .unwrap_or_else(|| panic!("case {name}: missing {column}"));
                assert!(
                    value == "accept" || value == "reject",
                    "case {name}: {column} must be accept or reject, got {value:?}"
                );
            }
            assert!(
                !case["note"].as_str().unwrap_or("").is_empty(),
                "case {name}: missing note"
            );
            let expected = case["structural"] == "accept";
            let result = parse_weight_map(text.as_bytes());
            assert_eq!(result.is_ok(), expected, "case {name}: {result:?}");
        }
        // The empty-map shape is a valid structural JSON document but not a
        // valid admitted inventory in any production consumer.
        let empty = cases
            .iter()
            .find(|case| case["name"] == "empty_map")
            .expect("empty_map fixture");
        assert_eq!(empty["structural"], "accept");
        assert_eq!(empty["desktop_weight_layout"], "reject");
        assert_eq!(empty["hf_planning"], "reject");
        assert_eq!(empty["android_admission"], "reject");
        assert!(
            parse_weight_map_non_empty(empty["index_text"].as_str().unwrap().as_bytes()).is_err()
        );
        let escaped = cases
            .iter()
            .find(|case| case["name"] == "escaped_valid")
            .expect("escaped_valid fixture");
        assert_eq!(escaped["structural"], "accept");
        assert_eq!(escaped["android_admission"], "accept");
        let map = parse_weight_map_non_empty(escaped["index_text"].as_str().unwrap().as_bytes())
            .expect("escaped valid fixture admitted");
        assert!(map.contains_key("lm_head.weight"));
    }
}
