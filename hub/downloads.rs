//! Deterministic transfer tests with no network or real weights.
use super::*;
use crate::studio::Studio;
use serde_json::{json, Value};

struct Sandbox(PathBuf);
impl Sandbox {
    fn new() -> Self {
        let dir = env::temp_dir().join(format!("hub-download-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn studio(&self) -> Studio {
        let mut s = Studio::new().unwrap();
        s.dir = self.0.clone();
        s.storage = crate::studio::storage::Storage::read(&s.dir).unwrap();
        s.downloads = Default::default();
        s.models = vec![sample("one"), sample("two"), sample("three")];
        s
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn sample(id: &str) -> Model {
    let mut m = Model::parse_index(include_bytes!("models.json"))
        .unwrap()
        .remove(0);
    m.file = id.to_owned();
    m.id = id.to_owned();
    m.files = ["a", "b", "c"]
        .map(|name| Part {
            name: name.into(),
            size: 4,
            sha256: format!("{:x}", Sha256::digest(b"data")),
        })
        .to_vec();
    m
}
fn stage(m: &Model, dir: &Path) {
    let stage = m.staged(dir);
    fs::create_dir_all(&stage).unwrap();
    for p in &m.files {
        fs::write(stage.join(&p.name), "data").unwrap();
    }
}
fn wait(s: &mut Studio) {
    for _ in 0..200 {
        s.poll_downloads();
        if !s.downloads.busy() {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!("queue did not drain: {}", s.state())
}
fn entry(s: &Studio, id: &str) -> Value {
    s.state()["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == id)
        .unwrap()
        .clone()
}

#[test]
fn parallel_resume_then_replace_only_damaged_managed_files() {
    let temp = Sandbox::new();
    let root = &temp.0;
    let m = sample("tiny");
    let cancel = AtomicBool::new(false);
    stage(&m, root);
    let stage = m.staged(root);
    fs::write(stage.join("a"), "da").unwrap();
    fs::remove_file(stage.join("b")).unwrap();
    let workers = AtomicUsize::new(0);
    let get = |url: &str, p: &Path, size: u64, _: &dyn Fn() -> bool| {
        assert!(url.starts_with("https://www.modelscope.cn/models/"));
        assert_eq!(size, 4);
        assert!(matches!(
            p.file_name().unwrap().to_str().unwrap(),
            "a" | "b"
        ));
        let offset = bytes(p);
        if p.ends_with("a") {
            assert_eq!(offset, 2)
        }
        workers.fetch_add(1, Ordering::SeqCst);
        for _ in 0..200 {
            if workers.load(Ordering::SeqCst) >= 2 {
                break;
            }
            thread::sleep(Duration::from_millis(5))
        }
        assert_eq!(workers.load(Ordering::SeqCst), 2);
        use std::io::Write;
        File::options()
            .create(true)
            .append(true)
            .open(p)
            .unwrap()
            .write_all(&b"data"[offset as usize..])
            .map_err(err)
    };
    let progress = Progress::default();
    m.transfer_with(root, &cancel, &progress, &get).unwrap();
    assert_eq!(progress.files.load(Ordering::Relaxed), 3);
    assert_eq!(progress.checked.load(Ordering::Relaxed), 12);
    let dest = m.path(root);
    assert!(m.installed(&dest));
    fs::write(dest.join("b"), "baad").unwrap();
    let calls = AtomicUsize::new(0);
    let bad = |_: &str, p: &Path, _: u64, _: &dyn Fn() -> bool| fs::write(p, "xxxx").map_err(err);
    assert!(m
        .verify_with(root, &cancel, &Progress::default(), true, &bad)
        .is_err());
    assert_eq!(fs::read(dest.join("b")).unwrap(), b"baad");
    assert!(!m.installed(&dest));
    let good = |_: &str, p: &Path, _: u64, _: &dyn Fn() -> bool| {
        assert!(p.ends_with("b"));
        calls.fetch_add(1, Ordering::Relaxed);
        fs::write(p, "data").map_err(err)
    };
    m.verify_with(root, &cancel, &Progress::default(), true, &good)
        .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(m.installed(&dest));
    fs::remove_file(dest.join("b")).unwrap();
    m.verify_with(root, &cancel, &Progress::default(), true, &good)
        .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    fs::remove_file(dest.join(".fastllm-hub")).unwrap();
    assert!(m
        .verify_with(root, &cancel, &Progress::default(), true, &good)
        .is_err());
}
#[test]
fn persistent_queue_deduplicates_reorders_and_restores_without_a_client() {
    let temp = Sandbox::new();
    let mut s = temp.studio();
    for m in &s.models {
        stage(m, &temp.0)
    }
    for id in ["one", "two", "three", "two"] {
        s.manage_download("model.download", json!({"id":id}))
            .unwrap();
    }
    assert_eq!(entry(&s, "two")["task"]["position"], 1);
    s.manage_download("model.prioritize", json!({"id":"three"}))
        .unwrap();
    assert_eq!(entry(&s, "two")["task"]["position"], 2);
    s.manage_download("model.pause", json!({"id":"two"}))
        .unwrap();
    assert_eq!(entry(&s, "two")["status"], "paused");
    let mut second = temp.studio();
    assert!(second
        .manage_download("model.download", json!({"id":"two"}))
        .is_err());
    drop(s);
    second.enable_downloads();
    wait(&mut second);
    for id in ["one", "three"] {
        assert_eq!(entry(&second, id)["status"], "installed")
    }
    assert_eq!(entry(&second, "two")["status"], "paused");
    second
        .manage_download("model.resume", json!({"id":"two"}))
        .unwrap();
    wait(&mut second);
    assert_eq!(entry(&second, "two")["verified"], true);
    second
        .manage_download("model.cancel", json!({"id":"two"}))
        .unwrap();
    assert!(entry(&second, "two")["task"].is_null());
    assert_eq!(entry(&second, "two")["status"], "installed");
}

#[test]
fn a_failed_transfer_does_not_block_the_next_model_or_lose_the_error() {
    let temp = Sandbox::new();
    let mut s = temp.studio();
    for m in &s.models {
        stage(m, &temp.0)
    }
    fs::write(s.models[0].staged(&temp.0).join("a"), "oops").unwrap();
    for id in ["three", "one", "two"] {
        s.manage_download("model.download", json!({"id":id}))
            .unwrap();
    }
    s.manage_download("model.pause", json!({"id":"three"}))
        .unwrap();
    drop(s);
    let mut s = temp.studio();
    s.models[2].revision = "b".repeat(40);
    s.enable_downloads();
    wait(&mut s);
    assert_eq!(entry(&s, "one")["status"], "failed");
    assert!(entry(&s, "one")["error"]
        .as_str()
        .unwrap()
        .contains("SHA-256"));
    assert!(!s.models[0].path(&temp.0).exists());
    assert_eq!(entry(&s, "two")["status"], "installed");
    assert!(entry(&s, "three")["task"].is_null());
    assert!(!s.downloads.pending("three"));
}

#[test]
fn first_transfer_error_stops_other_transfers_and_preserves_partial_files() {
    let temp = Sandbox::new();
    let m = sample("tiny");
    let ready = AtomicBool::new(false);
    let interrupted = AtomicBool::new(false);
    let get = |_: &str, path: &Path, _: u64, stop: &dyn Fn() -> bool| {
        if path.ends_with("a") {
            for _ in 0..200 {
                if ready.load(Ordering::Acquire) {
                    return Err("test error".into());
                }
                thread::sleep(Duration::from_millis(5));
            }
            panic!("second transfer did not start");
        }
        fs::write(path, "da").unwrap();
        ready.store(true, Ordering::Release);
        for _ in 0..200 {
            if stop() {
                interrupted.store(true, Ordering::Relaxed);
                return Err("interrupted".into());
            }
            thread::sleep(Duration::from_millis(5));
        }
        panic!("second transfer did not stop");
    };
    let err = m
        .transfer_with(&temp.0, &AtomicBool::new(false), &Progress::default(), &get)
        .unwrap_err();
    assert!(err.contains("test error"), "{err}");
    assert!(interrupted.load(Ordering::Relaxed));
    assert_eq!(fs::read(m.staged(&temp.0).join("b")).unwrap(), b"da");
    assert!(!m.path(&temp.0).exists());
}

#[test]
fn joint_download_pins_storage_shares_draft_and_restarts() {
    let tmp = Sandbox::new();
    let disk = Sandbox::new();
    let setup = || {
        let mut s = tmp.studio();
        s.models = vec![
            sample("fastq4"),
            sample("fastq4-fp8"),
            sample("fastq4-dflash2"),
        ];
        s.storage.bind(&s.dir, &mut s.models).unwrap();
        s
    };
    let mut s = setup();
    let root = s.register_storage(&disk.0).unwrap();
    assert!(s.register_storage(&disk.0).is_err());
    s.call("storage.default", json!({"id":root})).unwrap();
    let rev = s.models[0].revision.clone();
    let plan =
        |id: &str, d: &str| json!({"id":id,"revision":rev,"storage":root,"draft_revision":d});
    assert!(s
        .manage_download("model.install", plan("fastq4", &"f".repeat(40)))
        .is_err());
    assert!(s
        .manage_download(
            "model.install",
            json!({"id":"fastq4","revision":rev,"storage":"../escape"})
        )
        .is_err());
    assert!(!s.downloads.busy());
    for m in &s.models {
        stage(m, &disk.0);
    }
    s.manage_download("model.install", plan("fastq4", &rev))
        .unwrap();
    s.manage_download("model.install", plan("fastq4-fp8", &rev))
        .unwrap();
    assert_eq!(s.state()["drafts"][0]["task"]["position"], 1);
    assert_eq!(entry(&s, "fastq4-fp8")["task"]["position"], 2);
    assert!(s.call("storage.remove", json!({"id":root})).is_err());
    drop(s);
    let mut s = setup();
    s.enable_downloads();
    wait(&mut s);
    for m in &s.models {
        assert!(m.installed(&disk.0.join(&m.file)));
        assert!(!tmp.0.join(&m.file).exists())
    }
    for m in &s.models[..2] {
        assert_eq!(
            s.with_draft(m).draft.as_deref(),
            Some(disk.0.join("fastq4-dflash2").as_path())
        );
    }
    assert!(s.resolve("fastq4-dflash2").is_err());
    let state = s.state();
    assert_eq!(state["locations"][1]["used"], 36);
    assert_eq!(state["models"].as_array().unwrap().len(), 2);
    assert_eq!(state["drafts"].as_array().unwrap().len(), 1);
}
#[test]
fn renamed_weights_share_one_file_and_remove_or_repair_independently() {
    let tmp = Sandbox::new();
    let mut s = tmp.studio();
    let dir = &tmp.0;
    s.models.truncate(2);
    for m in &mut s.models {
        m.files.truncate(1);
    }
    s.models[1].files[0].name = "renamed.safetensors".into();
    let a = s.models[0].clone();
    let b = s.models[1].clone();
    stage(&a, dir);
    a.transfer(dir, &AtomicBool::new(false), &Progress::default())
        .unwrap();
    let view = entry(&s, "two");
    assert_eq!(view["reuse"]["bytes"], 4);
    assert_eq!(view["reuse"]["links"]["default"], 4);
    fs::create_dir(b.staged(dir)).unwrap();
    fs::write(b.staged(dir).join("renamed.safetensors"), "da").unwrap();
    assert_eq!(entry(&s, "two")["reuse"]["bytes"], 2);
    s.manage_download("model.download", json!({"id":"two"}))
        .unwrap();
    wait(&mut s);
    let src = a.path(dir).join("a");
    let dst = b.path(dir).join("renamed.safetensors");
    assert_eq!(identity(&src).unwrap().0, identity(&dst).unwrap().0);
    assert_eq!(s.state()["locations"][0]["used"], 4);
    fs::remove_file(&dst).unwrap();
    fs::write(&dst, "oops").unwrap();
    let p = Progress {
        reuse: Reuse::index(dir, &s.models).for_target("two"),
        ..Progress::default()
    };
    b.verify_with(dir, &AtomicBool::new(false), &p, true, &|_, _, _, _| {
        panic!("unexpected network")
    })
    .unwrap();
    assert_eq!(identity(&src).unwrap().0, identity(&dst).unwrap().0);
    a.remove(dir, false).unwrap();
    assert_eq!(fs::read(&dst).unwrap(), b"data");
    b.verify(dir, &AtomicBool::new(false), &Progress::default(), false)
        .unwrap();
    b.remove(dir, false).unwrap();
    assert_eq!(s.state()["locations"][0]["used"], 0);
}
#[test]
fn separate_volumes_copy_locally_without_charging_a_hardlink() {
    let tmp = Sandbox::new();
    let other = env::current_dir().unwrap();
    if crate::studio::storage::same_volume(&tmp.0, &other) {
        return;
    }
    let disk = Sandbox(other.join(format!(".hub-reuse-{}", uuid::Uuid::new_v4())));
    fs::create_dir(&disk.0).unwrap();
    let a = sample("one");
    let mut b = sample("two");
    b.root = Some(crate::studio::storage::canonical(&disk.0).unwrap());
    let cancel = AtomicBool::new(false);
    stage(&a, &tmp.0);
    a.transfer(&tmp.0, &cancel, &Progress::default()).unwrap();
    let index = Reuse::index(&tmp.0, &[a.clone(), b.clone()]).for_target("two");
    assert_eq!(index.estimate(&tmp.0, &b, &disk.0), (12, 0, 3));
    assert_eq!(index.needed(&tmp.0, &b), 12);
    let p = Progress {
        reuse: index,
        ..Progress::default()
    };
    fs::create_dir(b.staged(&tmp.0)).unwrap();
    fs::write(
        b.staged(&tmp.0)
            .join(format!(".reuse-{}", uuid::Uuid::new_v4())),
        "incomplete",
    )
    .unwrap();
    b.transfer_with(&tmp.0, &cancel, &p, &|_, _, _, _| {
        panic!("unexpected network")
    })
    .unwrap();
    assert_eq!(p.reused.load(Ordering::Relaxed), 12);
    a.remove(&tmp.0, false).unwrap();
    b.verify(&tmp.0, &cancel, &Progress::default(), false)
        .unwrap();
    b.remove(&tmp.0, false).unwrap();
}
#[test]
fn corrupt_sources_fall_back_without_writing_through_links() {
    let tmp = Sandbox::new();
    let root = &tmp.0;
    let mut a = sample("one");
    let mut b = sample("two");
    a.files.truncate(1);
    b.files.truncate(1);
    stage(&a, root);
    let cancel = AtomicBool::new(false);
    a.transfer(root, &cancel, &Progress::default()).unwrap();
    let src = a.path(root).join("a");
    fs::write(&src, "oops").unwrap();
    let index = Reuse::index(root, &[a.clone(), b.clone()]).for_target(&b.id);
    let p = Progress {
        reuse: index,
        ..Progress::default()
    };
    b.transfer_with(root, &cancel, &p, &|_, path, _, _| {
        fs::write(path, "data").map_err(err)
    })
    .unwrap();
    assert_eq!(p.reused.load(Ordering::Relaxed), 0);
    assert_eq!(fs::read(&src).unwrap(), b"oops");
    assert_ne!(
        identity(&src).unwrap().0,
        identity(&b.path(root).join("a")).unwrap().0
    );
    b.remove(root, false).unwrap();
    fs::create_dir(b.staged(root)).unwrap();
    fs::write(&src, "da").unwrap();
    fs::hard_link(&src, b.staged(root).join("a")).unwrap();
    b.transfer_with(root, &cancel, &Progress::default(), &|_, path, _, _| {
        assert!(!path.exists());
        fs::write(path, "data").map_err(err)
    })
    .unwrap();
    assert_eq!(fs::read(&src).unwrap(), b"da");
}
#[test]
fn scan_import_and_detach_never_modify_existing_weights() {
    let tmp = Sandbox::new();
    let root = Sandbox::new();
    let path = root.0.join("org").join("Muse");
    fs::create_dir_all(&path).unwrap();
    fs::write(path.join("config.json"), r#"{"model_type":"muse_glimmer","text_config":{"hidden_size":6656,"vocab_size":202048,"num_hidden_layers":52}}"#).unwrap();
    fs::write(
        path.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"a.safetensors"}}"#,
    )
    .unwrap();
    fs::write(path.join("a.safetensors"), "data").unwrap();
    fs::write(path.join("tokenizer.json"), "{}").unwrap();
    let mut s = tmp.studio();
    s.models = vec![sample("fastmuse")];
    let root_id = s.register_storage(&root.0).unwrap();
    assert!(s
        .call("storage.scan", json!({"id":"../../anywhere"}))
        .is_err());
    assert!(s.call("storage.scan", json!({"id":"default"})).is_err());
    s.call("storage.scan", json!({"id":root_id})).unwrap();
    let mut result = Value::Null;
    for _ in 0..100 {
        result = s.call("storage.results", json!({"id":root_id})).unwrap();
        if result["scanning"] == false {
            break;
        }
        thread::sleep(Duration::from_millis(10))
    }
    assert_eq!(result["items"][0]["id"], "fastmuse");
    let key = result["items"][0]["key"].clone();
    assert!(s.call("storage.import", json!({"id":"unknown"})).is_err());
    s.call("storage.import", json!({"id":key})).unwrap();
    assert_eq!(entry(&s, "fastmuse")["imported"], true);
    assert!(entry(&s, "fastmuse")["storage"].is_null());
    assert!(s.set_library(&path).is_err());
    assert!(s.call("storage.default", json!({"id":root_id})).is_err());
    s.call("storage.remove", json!({"id":root_id})).unwrap();
    assert!(s.models[0].remove(&s.dir, false).is_err());
    assert!(s
        .manage_download("model.download", json!({"id":"fastmuse"}))
        .is_err());
    drop(s);
    let mut s = tmp.studio();
    s.models = vec![sample("fastmuse")];
    s.storage.bind(&s.dir, &mut s.models).unwrap();
    assert_eq!(entry(&s, "fastmuse")["status"], "installed");
    s.call("storage.detach", json!({"id":"fastmuse"})).unwrap();
    assert_eq!(entry(&s, "fastmuse")["local"], false);
    assert_eq!(fs::read(path.join("a.safetensors")).unwrap(), b"data");
    assert!(s.inspect_import(&root.0).is_err());
    let picked = s.inspect_import(&path).unwrap();
    assert_eq!(picked["conflict"], false);
    s.call("storage.import", json!({"id":picked["key"]}))
        .unwrap();
    assert_eq!(s.state()["locations"].as_array().unwrap().len(), 1);
    assert_eq!(entry(&s, "fastmuse")["imported"], true);
    assert_eq!(fs::read(path.join("a.safetensors")).unwrap(), b"data");
}

#[test]
fn changing_library_preserves_jobs_and_rejects_stale_destinations() {
    let tmp = Sandbox::new();
    let disk = Sandbox::new();
    let mut s = tmp.studio();
    stage(&s.models[0], &s.dir);
    s.manage_download("model.download", json!({"id":"one"}))
        .unwrap();
    let state = s.set_library(&disk.0).unwrap();
    assert_eq!(state["locations"].as_array().unwrap().len(), 2);
    assert_eq!(entry(&s, "one")["storage"], "default");
    let library = entry(&s, "two")["storage"].clone();
    assert_ne!(library, "default");
    assert!(s.call("storage.scan", json!({"id":library})).is_err());
    assert!(s
        .manage_download(
            "model.install",
            json!({
                "id":"two", "revision":s.models[1].revision, "storage":"default"
            })
        )
        .is_err());
    stage(&s.models[1], &disk.0);
    s.manage_download("model.download", json!({"id":"two"}))
        .unwrap();
    s.enable_downloads();
    wait(&mut s);
    assert!(s.models[0].installed(&tmp.0.join("one")));
    assert!(s.models[1].installed(&disk.0.join("two")));
    assert!(!tmp.0.join("two").exists());
    assert!(!disk.0.join("one").exists());
}
