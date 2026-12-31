//! Cross-consumer structural admission equivalence over one golden fixture
//! inventory (`shared/shard_index_fixtures.json`). The same index text is
//! exercised through the shared reader (the structural layer used by Android
//! local admission), Desktop local admission (`data::weight_layout`) and HF
//! acquisition planning (`hf_acquisition::plan_request`). No test-only parser
//! is used: every call enters the production code path.
use crate::{data, hf_acquisition, shard_index};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;

/// Pinned expected Android production-admission result for every golden case.
/// These values are the contract asserted on the physical checks APK by the
/// `lxxx=shards_golden` control, which calls the actual Android production
/// admission function on the exact `index_text` of each case. The host test
/// pins the inventory and column values; it does not execute Android code.
const ANDROID_EXPECTED: [(&str, bool); 15] = [
    ("sharded", true),
    ("validmeta", true),
    ("duplicate", false),
    ("dupobj", false),
    ("distdup", false),
    ("conflictdup", false),
    ("escdup", false),
    ("badjson", false),
    ("nonobjmap", false),
    ("badvalue", false),
    ("nomap", false),
    ("nested", false),
    ("unsafe", false),
    ("empty_map", false),
    ("escaped_valid", true),
];

fn inventory() -> Vec<Value> {
    let raw: Value = serde_json::from_str(include_str!("../../../shared/shard_index_fixtures.json"))
        .expect("golden fixture inventory parses");
    assert_eq!(raw["schema"], "hierarchos-shard-index-fixtures-v1");
    let cases = raw["cases"].as_array().expect("cases array");
    // Exact cardinality and pinned fixture-ID inventory (single source:
    // shared/shard_index.rs::GOLDEN_CASE_IDS). Adding, removing or renaming a
    // fixture requires an explicit contract update here and in the consumer
    // columns; deletion of difficult cases fails this test.
    assert_eq!(cases.len(), shard_index::GOLDEN_CASE_IDS.len());
    let names: Vec<&str> = cases
        .iter()
        .map(|case| case["name"].as_str().expect("case name"))
        .collect();
    assert_eq!(names, shard_index::GOLDEN_CASE_IDS.to_vec());
    let mut unique = std::collections::BTreeSet::new();
    for item in cases {
        let name = item["name"].as_str().expect("case name");
        assert!(unique.insert(name), "duplicate golden fixture id {name}");
        assert!(item["index_text"].as_str().is_some_and(|t| !t.is_empty()), "{name}");
        for column in [
            "structural",
            "desktop_weight_layout",
            "hf_planning",
            "android_admission",
        ] {
            let value = item[column]
                .as_str()
                .unwrap_or_else(|| panic!("case {name}: missing {column}"));
            assert!(
                value == "accept" || value == "reject",
                "case {name}: {column} must be accept or reject, got {value:?}"
            );
        }
    }
    cases.clone()
}

fn case<'a>(cases: &'a [Value], name: &str) -> &'a Value {
    cases
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("missing golden case {name}"))
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "hierarchos-shard-contract-{}-{}-{}",
        std::process::id(),
        data::stamp(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn plan_for(index_text: &str) -> Result<Value, String> {
    let sha = "9fb191250dd56d0ba7ec9785a025ed29c03d5998";
    let config = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    });
    let tree = json!([
        {"type": "file", "path": "config.json", "size": 1},
        {"type": "file", "path": "tokenizer.json", "size": 1},
        {"type": "file", "path": "model.safetensors.index.json", "size": index_text.len()},
        {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 20,
         "lfs": {"oid": "b".repeat(64), "size": 20}},
        {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 30,
         "lfs": {"oid": "c".repeat(64), "size": 30}}
    ]);
    let metadata = json!({"id": "o/m", "sha": sha, "gated": false, "private": false});
    hf_acquisition::plan_request(&json!({
        "repo": "o/m",
        "requested_revision": "main",
        "metadata": metadata,
        "tree": tree,
        "config": config.to_string(),
        "index": index_text
    }))
}

#[test]
fn golden_inventory_structural_equivalence_across_consumers() {
    let cases = inventory();
    for item in &cases {
        let name = item["name"].as_str().expect("case name");
        let text = item["index_text"].as_str().expect("case index text");
        let structural_accept = item["structural"] == "accept";
        let desktop_accept = item["desktop_weight_layout"] == "accept";
        let hf_accept = item["hf_planning"] == "accept";
        let android_accept = item["android_admission"] == "accept";

        // Expected Android admission is pinned per fixture ID; the physical
        // checks APK asserts the same column against the actual Android
        // admission function, so drift on either side fails the contract.
        let expected_android = ANDROID_EXPECTED
            .iter()
            .find(|(id, _)| *id == name)
            .unwrap_or_else(|| panic!("case {name}: missing pinned Android expectation"))
            .1;
        assert_eq!(
            android_accept, expected_android,
            "case {name}: android_admission column disagrees with pinned contract"
        );

        // Host structural layer (shared parser only).
        let shared = shard_index::parse_weight_map(text.as_bytes());
        assert_eq!(
            shared.is_ok(),
            structural_accept,
            "case {name}: shared structural outcome {shared:?}"
        );
        let shared_admission = shard_index::parse_weight_map_non_empty(text.as_bytes());
        if shared_admission.is_ok() {
            assert!(shared.is_ok(), "case {name}: admission accepted unparsable index");
        }

        // Desktop production consumer.
        let dir = temp_dir(name);
        fs::write(dir.join("model.safetensors.index.json"), text).unwrap();
        let desktop = data::weight_layout(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(
            desktop.is_ok(),
            desktop_accept,
            "case {name}: desktop outcome {desktop:?}"
        );
        if desktop.is_err() && shared_admission.is_ok() {
            // Any rejection after shared admission must come from Desktop's own
            // documented path policy, not from a parser discrepancy.
            assert!(
                name == "nested" || name == "unsafe",
                "case {name}: desktop rejected a structurally admissible index: {desktop:?}"
            );
        }

        // HF production planning consumer.
        let hf = plan_for(text);
        assert_eq!(hf.is_ok(), hf_accept, "case {name}: hf outcome {hf:?}");
        if hf.is_err() && shared_admission.is_ok() {
            // HF rejects only the documented nested and unsafe path policies
            // after the shared admission layer accepts the index.
            assert!(
                name == "nested" || name == "unsafe",
                "case {name}: hf rejected a structurally admissible index: {hf:?}"
            );
        }

        if !structural_accept {
            // An ambiguous or malformed index must be rejected by every
            // production consumer, never only by the shared parser.
            assert!(desktop.is_err(), "case {name}: desktop accepted an invalid index");
            assert!(hf.is_err(), "case {name}: hf planning accepted an invalid index");
            assert!(
                shared_admission.is_err(),
                "case {name}: shared admission accepted an invalid index"
            );
        }
        if name == "empty_map" {
            // Shared empty-map invariant: structural shape is valid, admission
            // fails in the shared layer, and both host consumers reject.
            assert!(shared.is_ok());
            assert!(shared_admission.is_err());
            assert!(desktop.is_err());
            assert!(hf.is_err());
        }
        if name == "escaped_valid" {
            let map = shared_admission.expect("escaped valid name admitted");
            assert!(map.contains_key("lm_head.weight"));
        }
        if name == "sharded" || name == "validmeta" {
            assert!(shared.is_ok() && desktop.is_ok() && hf.is_ok(), "{name}");
            assert!(!android_accept || expected_android, "{name}");
        }
        if name == "nested" {
            // Desktop accepts the relative subfolder path shape and checks
            // inventory existence later; HF and Android reject it outright.
            assert!(desktop_accept && !hf_accept && !android_accept, "{name}");
        }
        if name == "unsafe" {
            assert!(!desktop_accept && !hf_accept && !android_accept, "{name}");
        }
    }
}

#[test]
fn duplicate_top_level_weight_map_rejected_by_every_consumer() {
    let cases = inventory();
    for name in ["dupobj", "distdup", "conflictdup"] {
        let item = case(&cases, name);
        let text = item["index_text"].as_str().unwrap();
        let shared = shard_index::parse_weight_map(text.as_bytes()).unwrap_err();
        assert!(
            shared.contains("Duplicate top-level weight_map"),
            "{name}: {shared}"
        );

        let dir = temp_dir(name);
        fs::write(dir.join("model.safetensors.index.json"), text).unwrap();
        let desktop = data::weight_layout(&dir).unwrap_err().to_string();
        let _ = fs::remove_dir_all(&dir);
        assert!(
            desktop.contains("Duplicate top-level weight_map"),
            "{name}: {desktop}"
        );

        let hf = plan_for(text).unwrap_err();
        assert!(
            hf.contains("Duplicate top-level weight_map"),
            "{name}: {hf}"
        );
    }
    // Duplicate tensor names through JSON escapes are rejected the same way.
    let item = case(&cases, "escdup");
    let text = item["index_text"].as_str().unwrap();
    let shared = shard_index::parse_weight_map(text.as_bytes()).unwrap_err();
    assert!(shared.contains("Duplicate tensor definition"), "{shared}");
    let dir = temp_dir("escdup");
    fs::write(dir.join("model.safetensors.index.json"), text).unwrap();
    let desktop = data::weight_layout(&dir).unwrap_err().to_string();
    let _ = fs::remove_dir_all(&dir);
    assert!(desktop.contains("Duplicate tensor definition"), "{desktop}");
    let hf = plan_for(text).unwrap_err();
    assert!(hf.contains("Duplicate tensor definition"), "{hf}");
}

#[test]
fn valid_single_and_sharded_layouts_remain_supported() {
    let dir = temp_dir("single");
    fs::write(dir.join("model.safetensors"), b"weights").unwrap();
    let (sharded, shards, index) = data::weight_layout(&dir).unwrap();
    assert!(!sharded);
    assert_eq!(shards, vec!["model.safetensors".to_owned()]);
    assert!(index.is_none());
    let _ = fs::remove_dir_all(&dir);

    let cases = inventory();
    let valid = case(&cases, "sharded");
    // Desktop sharded layout returns deterministic shard order.
    let dir = temp_dir("sharded");
    fs::write(
        dir.join("model.safetensors.index.json"),
        valid["index_text"].as_str().unwrap(),
    )
    .unwrap();
    let (sharded, shards, index) = data::weight_layout(&dir).unwrap();
    assert!(sharded);
    assert_eq!(
        shards,
        vec![
            "model-00001-of-00002.safetensors".to_owned(),
            "model-00002-of-00002.safetensors".to_owned()
        ]
    );
    assert!(index.is_some());
    let _ = fs::remove_dir_all(&dir);

    // HF planning still accepts a single-file model.safetensors layout.
    let sha = "9fb191250dd56d0ba7ec9785a025ed29c03d5998";
    let config = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    });
    let tree = json!([
        {"type": "file", "path": "config.json", "size": 1},
        {"type": "file", "path": "tokenizer.json", "size": 1},
        {"type": "file", "path": "model.safetensors", "size": 16,
         "lfs": {"oid": "a".repeat(64), "size": 16}}
    ]);
    let plan = hf_acquisition::plan_request(&json!({
        "repo": "o/m",
        "requested_revision": "main",
        "metadata": {"id": "o/m", "sha": sha, "gated": false, "private": false},
        "tree": tree,
        "config": config.to_string()
    }))
    .expect("single-file plan");
    assert_eq!(plan["sharded"], false);
    assert_eq!(plan["weights"], "model.safetensors");
    assert_eq!(plan["file_count"], 3);
}
