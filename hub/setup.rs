use super::*;

fn layout(id: &str, cards: &[u32], host: u32) -> Value {
    let model = Model::parse_index(include_bytes!("models.json"))
        .unwrap()
        .into_iter()
        .find(|m| m.id == id)
        .unwrap();
    let cards: Vec<_> = cards.iter().map(|n| n * 1024).collect();
    estimate(
        &model,
        &cards,
        host * 1024,
        id != "fastmuse",
        id != "fastmuse",
    )
}

#[test]
fn capacity_is_not_the_download_size() {
    assert_eq!(layout("fastq4", &[32], 8)["level"], "gpu");
    assert_eq!(layout("fastq4", &[16], 32)["level"], "hybrid");
    assert_eq!(layout("fastq4", &[16], 8)["level"], "review");
    assert_eq!(layout("fastq4-fp8", &[16], 48)["level"], "hybrid");
    assert_eq!(layout("fastnano", &[16], 64)["level"], "hybrid");
    assert_eq!(layout("fastdsv41", &[16], 512)["level"], "review");
    assert_eq!(layout("fastmuse", &[16, 24], 256)["level"], "blocked");
    assert_eq!(layout("fastmuse", &[48], 16)["level"], "gpu");
    assert_eq!(layout("fasthy4flash", &[48], 128)["level"], "hybrid");
    assert_eq!(layout("fasthy4flash", &[48], 16)["level"], "review");
}

#[test]
fn shared_launch_requires_matching_revisions_hardware_and_resolved_plan() {
    let m = Model::parse_index(include_bytes!("models.json"))
        .unwrap()
        .remove(0);
    let mut s: Shared = parse(json!({
        "revision":m.revision, "mode":"gpu", "draft":7, "peak":14000,"host":512,
        "options":{"engine":"fastq4","parallel":"tp","speculative":"dflash2","draft_tokens":7,
        "context":8192,"concurrency":1,"chunk":512,"prefix_cache":"on","kv":"fp8"}
    }))
    .unwrap();
    let mut caps = json!({"gpus":[{"available":16000}],"host_mib":1024,"precision":[],"speculative":["dflash2"]});
    assert!(s.check(&caps).is_err());
    caps["gpus"][0]["available"] = json!(12000);
    caps["gpus"]
        .as_array_mut()
        .unwrap()
        .push(json!({"available":12000}));
    assert!(s.check(&caps).is_err());
    caps["gpus"] = json!([{"available":16000},{"available":16000}]);
    s.check(&caps).unwrap();
    caps["kv"] = json!(["bf16"]);
    assert!(s.check(&caps).is_err());
    let mut plan = json!({"mode":"gpu","kv":"fp8","parallel":"tp","draft_tokens":7});
    assert!(s.matches(&plan));
    plan["mode"] = json!("hybrid");
    assert!(!s.matches(&plan));
    s.validate(&m, true).unwrap();
    assert!(s.validate(&m, false).is_err());
    s.options["devices"] = json!([0, 1]);
    assert!(s.validate(&m, true).is_err());
    s.options.as_object_mut().unwrap().remove("devices");
    s.revision = Some("f".repeat(40));
    assert!(s.validate(&m, true).is_err());
}

#[test]
fn confirmation_is_bound_to_the_node_snapshot_and_job() {
    let mut s = Studio::new().unwrap();
    let id = s.models[0].id.clone();
    let input = json!({"id":id,"ticket":"obsolete"});
    assert!(s.begin_setup(input.clone()).is_err());
    s.advisor.result = Some((
        Instant::now(),
        json!({"ticket":"obsolete","models":{id.clone():{"snapshot":"other","level":"gpu"}}}),
    ));
    assert!(s.begin_setup(input.clone()).is_err());
    s.setup = Some(Setup {
        token: "current".into(),
        request: parse(input).unwrap(),
        snapshot: "obsolete".into(),
        installed: true,
        draft: None,
        stage: Stage::Downloading,
    });
    assert!(s.cancel_setup("wrong".into()).is_err());
    s.advance_setup();
    assert_eq!(s.setup.as_ref().unwrap().view()["stage"], "failed");
    s.cancel_setup("current".into()).unwrap();
    assert!(s.setup.is_none() && s.loading.is_none());
}
