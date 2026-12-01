//! Interface translations. Texts live in `lang/UK.json` and `lang/FR.json` (compiled
//! into the binary); the current language is global and can change at any time.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const UK: usize = 0;
pub const FR: usize = 1;

static LANG: AtomicUsize = AtomicUsize::new(UK);

fn tables() -> &'static [HashMap<String, String>; 2] {
    static T: OnceLock<[HashMap<String, String>; 2]> = OnceLock::new();
    T.get_or_init(|| {
        let load = |src: &str| -> HashMap<String, String> { serde_json::from_str(src).expect("lang file") };
        [load(include_str!("../lang/UK.json")), load(include_str!("../lang/FR.json"))]
    })
}

pub fn set(lang: usize) {
    LANG.store(lang.min(1), Ordering::Relaxed);
}

pub fn get() -> usize {
    LANG.load(Ordering::Relaxed)
}

/// Text for `key` in the current language (falls back to English, then to the key).
pub fn tr(key: &str) -> String {
    let t = tables();
    t[get()].get(key).or_else(|| t[UK].get(key)).cloned().unwrap_or_else(|| key.to_string())
}

/// Like [`tr`], replacing `{0}`, `{1}`, … with `args`.
pub fn trf(key: &str, args: &[String]) -> String {
    let mut s = tr(key);
    for (i, a) in args.iter().enumerate() {
        s = s.replace(&format!("{{{i}}}"), a);
    }
    s
}

/// Every key must exist in both files, with the same placeholders.
pub fn check() -> Result<(), String> {
    let t = tables();
    for (a, b, name) in [(&t[UK], &t[FR], "FR"), (&t[FR], &t[UK], "UK")] {
        for (k, v) in a {
            let other = b.get(k).ok_or(format!("{k} missing in {name}.json"))?;
            for i in 0..8 {
                let ph = format!("{{{i}}}");
                if v.contains(&ph) != other.contains(&ph) {
                    return Err(format!("{k}: placeholder {ph} differs between languages"));
                }
            }
        }
    }
    Ok(())
}
