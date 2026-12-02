//! Command-line game package assembler.
use std::{env, path::PathBuf, process::ExitCode};
use z_ideal_assets::{GamePackageBuildOptions, GamePackageBuilder};

#[derive(Debug, Default, PartialEq, Eq)]
struct ExportConfig {
    name: Option<String>,
    project: Option<PathBuf>,
    scene: Option<String>,
    runtime: Option<PathBuf>,
    target_os: Option<String>,
    target_arch: Option<String>,
    scripts: Option<PathBuf>,
    audio: Option<PathBuf>,
    output: Option<PathBuf>,
}

impl ExportConfig {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(option) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {option}"))?;
            let duplicate = match option.as_str() {
                "--name" => config.name.replace(value).is_some(),
                "--project" => config.project.replace(value.into()).is_some(),
                "--scene" => config.scene.replace(value).is_some(),
                "--runtime" => config.runtime.replace(value.into()).is_some(),
                "--target-os" => config.target_os.replace(value).is_some(),
                "--target-arch" => config.target_arch.replace(value).is_some(),
                "--scripts" => config.scripts.replace(value.into()).is_some(),
                "--audio" => config.audio.replace(value.into()).is_some(),
                "--output" => config.output.replace(value.into()).is_some(),
                _ => return Err(format!("unknown option: {option}")),
            };
            if duplicate {
                return Err(format!("duplicate option: {option}"));
            }
        }
        for (flag, present) in [
            ("--name", config.name.is_some()),
            ("--project", config.project.is_some()),
            ("--scene", config.scene.is_some()),
            ("--runtime", config.runtime.is_some()),
            ("--target-os", config.target_os.is_some()),
            ("--target-arch", config.target_arch.is_some()),
            ("--output", config.output.is_some()),
        ] {
            if !present {
                return Err(format!("required option missing: {flag}"));
            }
        }
        Ok(config)
    }
}

fn print_help() {
    println!(
        "Z Ideal Export\nUsage:\n  z-ideal-export --name <game-name> --project <project-root> --scene <relative-scene> --runtime <runtime-executable> --target-os <linux|windows|macos> --target-arch <x86_64|aarch64> --output <new-package-directory> [--scripts <cooked-lua-package>] [--audio <cooked-audio-package>]\n\nThe destination must not already exist. The runtime executable is copied to bin/<filename>. Optional script/audio inputs must already be cooked and verified."
    );
}

fn run() -> Result<(), String> {
    let config = ExportConfig::parse(env::args().skip(1))?;
    let options = GamePackageBuildOptions {
        game_name: config.name.expect("required by parser"),
        project_root: config.project.expect("required by parser"),
        entry_scene: config.scene.expect("required by parser"),
        runtime_executable: config.runtime.expect("required by parser"),
        target_os: config.target_os.expect("required by parser"),
        target_arch: config.target_arch.expect("required by parser"),
        scripts_package: config.scripts,
        audio_package: config.audio,
        destination: config.output.expect("required by parser"),
    };
    let result = GamePackageBuilder
        .build(&options)
        .map_err(|error| error.to_string())?;
    println!(
        "Exported {} file(s) to {}",
        result.manifest.files.len(),
        result.directory.display()
    );
    println!(
        "Run from the package directory with: ./{} --package .",
        result.executable
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.as_slice() == ["--help"] {
        print_help();
        return ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("z-ideal-export: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_required_and_optional_export_options() {
        let config = ExportConfig::parse(
            [
                "--name",
                "Demo",
                "--project",
                "project",
                "--scene",
                "scenes/main.zscene",
                "--runtime",
                "runtime",
                "--target-os",
                "linux",
                "--target-arch",
                "x86_64",
                "--output",
                "release/demo",
                "--audio",
                "cooked/audio",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("parse");
        assert_eq!(config.name.as_deref(), Some("Demo"));
        assert_eq!(config.target_os.as_deref(), Some("linux"));
        assert_eq!(config.target_arch.as_deref(), Some("x86_64"));
        assert_eq!(
            config.audio.as_deref(),
            Some(std::path::Path::new("cooked/audio"))
        );
    }
    #[test]
    fn rejects_missing_duplicate_and_unknown_options() {
        assert!(ExportConfig::parse(Vec::<String>::new()).is_err());
        assert!(ExportConfig::parse(["--name", "A", "--name", "B"].map(str::to_owned)).is_err());
        assert!(ExportConfig::parse(["--unknown", "x"].map(str::to_owned)).is_err());
    }
}
