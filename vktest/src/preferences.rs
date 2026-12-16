use serde::{Deserialize, Serialize, Serializer};
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use vkengine::CameraController;
use vkengine::scene::{EXPOSURE_EV_RANGE, HDR_HEADROOM_RANGE, RenderSettings, ToneMapper};

const VERSION: u32 = 1;
const SAVE_DELAY: Duration = Duration::from_millis(400);
pub(crate) const MOUSE_SENSITIVITY_RANGE: RangeInclusive<f32> = 0.001..=2.0;

#[derive(Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct Preferences {
    version: u32,
    pub input: InputPreferences,
    pub graphics: GraphicsPreferences,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            version: VERSION,
            input: InputPreferences::default(),
            graphics: GraphicsPreferences::default(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct InputPreferences {
    #[serde(serialize_with = "serialize_mouse_sensitivity")]
    pub mouse_sensitivity: f32,
}

fn serialize_mouse_sensitivity<S: Serializer>(value: &f32, serializer: S) -> Result<S::Ok, S::Error> {
    // TOML stores floats as f64. Widen the shortest decimal that round-trips
    // as an f32 to avoid printing the extra digits from a direct cast.
    let decimal = value.to_string().parse::<f64>().map_err(serde::ser::Error::custom)?;
    serializer.serialize_f64(decimal)
}

impl Default for InputPreferences {
    fn default() -> Self {
        Self {
            mouse_sensitivity: CameraController::default().sensitivity,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(remote = "ToneMapper", rename_all = "kebab-case")]
enum ToneMapperPreference {
    Reinhard,
    KhronosPbrNeutral,
    UnityNeutral,
    AcesHill,
}

#[derive(Clone, Copy, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct GraphicsPreferences {
    pub msaa_samples: Option<u32>,
    pub vsync: Option<bool>,
    pub front_to_back: bool,
    #[serde(with = "ToneMapperPreference")]
    pub tone_mapper: ToneMapper,
    pub exposure_ev: f32,
    pub hdr_compositing: Option<bool>,
    pub hdr_display_output: bool,
    pub hdr_headroom: Option<f32>,
}

impl GraphicsPreferences {
    pub(crate) fn render_settings(self) -> RenderSettings {
        let defaults = RenderSettings::default();
        RenderSettings {
            msaa_samples: self.msaa_samples.unwrap_or(defaults.msaa_samples),
            vsync: self.vsync.unwrap_or(defaults.vsync),
            front_to_back: self.front_to_back,
            tone_mapper: self.tone_mapper,
            exposure_ev: self.exposure_ev,
            hdr_compositing: self.hdr_compositing,
            hdr_display_output: self.hdr_display_output,
            hdr_headroom: self.hdr_headroom.unwrap_or(defaults.hdr_headroom),
        }
    }
}

pub(crate) fn supported_msaa(requested: u32, supported: impl Iterator<Item = u32>) -> u32 {
    supported.filter(|&samples| samples <= requested).max().unwrap_or(1)
}

pub(crate) struct PreferenceStore {
    path: Option<PathBuf>,
    preferences: Preferences,
    saved: Preferences,
    save_at: Option<Instant>,
    message: Option<&'static str>,
}

impl PreferenceStore {
    pub(crate) fn load() -> Self {
        Self::load_from(dirs::config_dir().map(|dir| dir.join("vktest").join("settings.toml")))
    }

    fn load_from(mut path: Option<PathBuf>) -> Self {
        let (preferences, message) = match path.as_deref() {
            Some(file) => match read_preferences(file) {
                Ok(preferences) => (preferences, None),
                Err(error) => {
                    tracing::warn!(path = %file.display(), %error, "Could not load preferences");
                    path = None;
                    (
                        Preferences::default(),
                        Some("The preferences file could not be loaded. Changes apply to this session."),
                    )
                }
            },
            None => {
                tracing::warn!("Could not locate the user configuration directory");
                (
                    Preferences::default(),
                    Some("No configuration directory is available. Changes apply to this session."),
                )
            }
        };
        Self {
            path,
            preferences,
            saved: preferences,
            save_at: None,
            message,
        }
    }

    pub(crate) fn preferences(&self) -> Preferences {
        self.preferences
    }

    pub(crate) fn message(&self) -> Option<&'static str> {
        self.message
    }

    pub(crate) fn update(&mut self, preferences: Preferences) {
        if self.preferences != preferences {
            self.preferences = preferences;
            self.save_at = (self.path.is_some() && preferences != self.saved).then(|| Instant::now() + SAVE_DELAY);
            if self.path.is_some() && preferences == self.saved {
                self.message = None;
            }
        }
    }

    pub(crate) fn save_if_due(&mut self) {
        if self.save_at.is_some_and(|deadline| Instant::now() >= deadline) {
            self.flush();
        }
    }

    pub(crate) fn flush(&mut self) {
        let Some(path) = &self.path else { return };
        self.save_at = None;
        if self.preferences == self.saved {
            return;
        }
        match write_preferences(path, &self.preferences) {
            Ok(()) => {
                self.saved = self.preferences;
                self.message = None;
            }
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "Could not save preferences");
                self.message = Some("Preferences could not be saved.");
            }
        }
    }
}

fn read_preferences(path: &Path) -> Result<Preferences, Box<dyn Error>> {
    let contents = match fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Preferences::default()),
        Err(error) => return Err(error.into()),
    };
    let preferences: Preferences = toml::from_str(&contents)?;
    if preferences.version != VERSION {
        return Err(format!("Unsupported preferences version {}", preferences.version).into());
    }
    if !MOUSE_SENSITIVITY_RANGE.contains(&preferences.input.mouse_sensitivity) {
        return Err("Mouse sensitivity is out of range".into());
    }
    if preferences
        .graphics
        .msaa_samples
        .is_some_and(|samples| !samples.is_power_of_two() || samples > 64)
    {
        return Err("Invalid MSAA sample count".into());
    }
    if !EXPOSURE_EV_RANGE.contains(&preferences.graphics.exposure_ev) {
        return Err("Exposure is out of range".into());
    }
    if preferences
        .graphics
        .hdr_headroom
        .is_some_and(|peak| !HDR_HEADROOM_RANGE.contains(&peak))
    {
        return Err("HDR headroom is out of range".into());
    }
    Ok(preferences)
}

fn write_preferences(path: &Path, preferences: &Preferences) -> Result<(), Box<dyn Error>> {
    let contents = toml::to_string_pretty(preferences)?;
    let directory = path.parent().expect("preferences path includes the configuration directory");
    fs::create_dir_all(directory)?;
    let mut temp = tempfile::NamedTempFile::new_in(directory)?;
    temp.write_all(contents.as_bytes())?;
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::Arguments;
    use clap::Parser;

    #[test]
    fn rewrites_mouse_sensitivity_as_a_short_decimal_without_changing_its_value() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.toml");
        fs::write(&path, "[input]\nmouse_sensitivity = 0.10000000149011612\n").unwrap();
        let mut store = PreferenceStore::load_from(Some(path.clone()));
        let mut preferences = store.preferences();
        preferences.graphics.vsync = Some(false);
        store.update(preferences);
        store.flush();

        let contents = fs::read_to_string(&path).unwrap();
        assert!(contents.lines().any(|line| line == "mouse_sensitivity = 0.1"));
        assert_eq!(
            read_preferences(&path).unwrap().input.mouse_sensitivity,
            preferences.input.mouse_sensitivity
        );
    }

    #[test]
    fn changes_persist_without_copying_session_overrides() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.toml");
        fs::write(&path, "[graphics]\nmsaa_samples = 4\nvsync = true\n").unwrap();
        let mut store = PreferenceStore::load_from(Some(path.clone()));
        let mut preferences = store.preferences();
        assert_eq!(preferences.input.mouse_sensitivity, InputPreferences::default().mouse_sensitivity);

        let args = Arguments::parse_from(["vktest", "--msaa", "1", "--vsync", "off"]);
        assert_eq!(
            args.render_settings(preferences.graphics.render_settings()),
            RenderSettings {
                msaa_samples: 1,
                vsync: false,
                ..RenderSettings::default()
            }
        );
        preferences.input.mouse_sensitivity = 0.25;
        preferences.graphics.tone_mapper = ToneMapper::Reinhard;
        preferences.graphics.exposure_ev = -1.5;
        preferences.graphics.hdr_compositing = Some(false);
        preferences.graphics.front_to_back = true;
        preferences.graphics.hdr_display_output = true;
        preferences.graphics.hdr_headroom = Some(6.0);
        store.update(preferences);
        assert!(store.save_at.is_some());
        assert!(!fs::read_to_string(&path).unwrap().contains("mouse_sensitivity"));
        store.flush();

        let restored = PreferenceStore::load_from(Some(path)).preferences();
        assert_eq!(restored.input.mouse_sensitivity, 0.25);
        assert_eq!(
            restored.graphics.render_settings(),
            RenderSettings {
                msaa_samples: 4,
                vsync: true,
                front_to_back: true,
                tone_mapper: ToneMapper::Reinhard,
                exposure_ev: -1.5,
                hdr_compositing: Some(false),
                hdr_display_output: true,
                hdr_headroom: 6.0,
            }
        );
    }

    #[test]
    fn new_tone_mappers_round_trip_by_name() {
        for (mode, name) in [(ToneMapper::UnityNeutral, "unity-neutral"), (ToneMapper::AcesHill, "aces-hill")] {
            let graphics = GraphicsPreferences {
                tone_mapper: mode,
                ..GraphicsPreferences::default()
            };
            let serialized = toml::to_string(&graphics).unwrap();
            assert!(serialized.contains(&format!("tone_mapper = \"{name}\"")));
            let restored: GraphicsPreferences = toml::from_str(&serialized).unwrap();
            assert_eq!(restored.tone_mapper, mode);
        }
    }

    #[test]
    fn invalid_file_is_preserved_after_session_edits() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.toml");
        let broken = "[invalid";
        fs::write(&path, broken).unwrap();
        let mut store = PreferenceStore::load_from(Some(path.clone()));
        assert!(store.message().is_some());
        let mut preferences = store.preferences();
        preferences.graphics.vsync = Some(false);
        store.update(preferences);
        store.flush();
        assert_eq!(store.preferences().graphics.vsync, Some(false));
        assert_eq!(fs::read_to_string(path).unwrap(), broken);
    }

    #[test]
    fn chooses_the_highest_supported_msaa_at_or_below_the_preference() {
        assert_eq!(supported_msaa(4, [1, 2, 4, 8].into_iter()), 4);
        assert_eq!(supported_msaa(8, [1, 2, 4].into_iter()), 4);
        assert_eq!(supported_msaa(4, [1, 8].into_iter()), 1);
    }
}
