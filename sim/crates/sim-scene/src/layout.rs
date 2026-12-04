//! Parses the placed-object list in `layout.json`.
use anyhow::{Context, Result, ensure};
use glam::Vec3;

/// One placed asset from `layout.json` with its world axis-aligned bounding box.
#[derive(Clone, Debug, PartialEq)]
pub struct CityObject {
    pub class: u32,
    pub asset: String,
    pub center: Vec3,
    pub half: Vec3,
}

/// Index of the class named `name` in `layout.json`'s class list.
pub(crate) fn class_index(classes: &[serde_json::Value], name: &str) -> Result<u32> {
    classes
        .iter()
        .position(|class| class.as_str() == Some(name))
        .map(|index| index as u32)
        .with_context(|| format!("layout lacks class {name}"))
}

/// Objects in layout order, each with its world AABB.
pub(crate) fn objects(json: &serde_json::Value, classes: &[serde_json::Value]) -> Result<Vec<CityObject>> {
    let entries = json["objects"].as_array().context("layout lacks objects")?;
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let (min, max) = (read_vector(entry, "min", index)?, read_vector(entry, "max", index)?);
            ensure!(min.is_finite() && max.is_finite() && min.cmple(max).all(), "object {index} has an invalid box");
            let class_name = entry["class"].as_str().with_context(|| format!("object {index} lacks class"))?;
            let class = class_index(classes, class_name)?;
            let asset = entry["asset"].as_str().unwrap_or_default().to_owned();
            Ok(CityObject { class, asset, center: (min + max) * 0.5, half: (max - min) * 0.5 })
        })
        .collect()
}

fn read_vector(entry: &serde_json::Value, key: &str, index: usize) -> Result<Vec3> {
    let values = entry[key].as_array().with_context(|| format!("object {index} lacks {key}"))?;
    ensure!(values.len() == 3, "object {index} {key} must have 3 values");
    let numbers: Vec<f32> = values
        .iter()
        .map(|value| value.as_f64().map(|value| value as f32))
        .collect::<Option<_>>()
        .with_context(|| format!("object {index} {key} is not numeric"))?;
    Ok(Vec3::new(numbers[0], numbers[1], numbers[2]))
}
