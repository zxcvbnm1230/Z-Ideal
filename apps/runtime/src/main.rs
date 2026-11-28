//! Z Ideal packaged-game process entry point.
#![forbid(unsafe_code)]

use std::{
    env, fs,
    path::PathBuf,
    process::ExitCode,
    time::{Duration, Instant},
};

use winit::{
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow},
    window::{Window, WindowId},
};
use z_ideal_platform::{
    PlatformApplication, PlatformError, PlatformEventLoop, WindowConfig, create_window,
};
use z_ideal_renderer::{SwapchainConfig, VulkanConfig, VulkanWindowRenderer, WindowFrameResult};
use z_ideal_runtime::{RuntimeScriptPackage, RuntimeSimulation, RuntimeSimulationConfig};

#[derive(Debug, Default, PartialEq, Eq)]
struct LaunchConfig {
    scene: Option<PathBuf>,
    scripts: Option<PathBuf>,
}

impl LaunchConfig {
    fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Self, String> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(option) = args.next() {
            let name = option
                .to_str()
                .ok_or_else(|| "runtime options must be valid UTF-8".to_owned())?;
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {name}"))?;
            let target = match name {
                "--scene" => &mut config.scene,
                "--scripts" => &mut config.scripts,
                _ => return Err(format!("unknown runtime option: {name}")),
            };
            if target.replace(PathBuf::from(value)).is_some() {
                return Err(format!("duplicate runtime option: {name}"));
            }
        }
        Ok(config)
    }
}

struct GameRuntime {
    simulation: RuntimeSimulation,
    window: Option<Window>,
    renderer: Option<VulkanWindowRenderer>,
    last_frame: Instant,
    frame_count: u64,
    presented_frame_count: u64,
    minimized: bool,
}

impl GameRuntime {
    fn new(config: LaunchConfig) -> Result<Self, String> {
        let mut simulation = RuntimeSimulation::new(RuntimeSimulationConfig::default())
            .map_err(|error| format!("could not initialize runtime simulation: {error}"))?;

        if let Some(package_directory) = config.scripts {
            let package = RuntimeScriptPackage::open(&package_directory).map_err(|error| {
                format!(
                    "could not open script package {}: {error}",
                    package_directory.display()
                )
            })?;
            tracing::info!(
                package = %package.directory().display(),
                scripts = package.len(),
                "mounted verified script package"
            );
            simulation
                .mount_script_package(package)
                .map_err(|error| format!("could not mount script package: {error}"))?;
        }

        if let Some(scene_path) = config.scene {
            let source = fs::read_to_string(&scene_path).map_err(|error| {
                format!("could not read scene {}: {error}", scene_path.display())
            })?;
            simulation
                .world_mut()
                .load_scene_json(&source)
                .map_err(|error| {
                    format!("could not load scene {}: {error}", scene_path.display())
                })?;
            tracing::info!(
                scene = %scene_path.display(),
                entities = simulation.world().entities().len(),
                "loaded runtime scene"
            );
        }

        Ok(Self {
            simulation,
            window: None,
            renderer: None,
            last_frame: Instant::now(),
            frame_count: 0,
            presented_frame_count: 0,
            minimized: false,
        })
    }

    fn report_error(error: impl std::fmt::Display) -> PlatformError {
        PlatformError::Application(error.to_string())
    }
}

impl PlatformApplication for GameRuntime {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) -> Result<(), PlatformError> {
        if self.window.is_none() {
            let window = create_window(event_loop, &WindowConfig::default())?;
            self.last_frame = Instant::now();
            let initial_size = window.inner_size();
            self.minimized = initial_size.width == 0 || initial_size.height == 0;
            tracing::info!(
                title = %window.title(),
                size = ?initial_size,
                minimized = self.minimized,
                "runtime window created"
            );
            let renderer = VulkanWindowRenderer::new(
                &window,
                &VulkanConfig {
                    application_name: "Z Ideal Runtime".to_owned(),
                    enable_validation: false,
                },
                SwapchainConfig::default(),
            )
            .map_err(|error| {
                PlatformError::Application(format!(
                    "could not initialize Vulkan window renderer: {error}"
                ))
            })?;
            tracing::info!(
                device = %renderer.device_info().name,
                "Vulkan window renderer initialized"
            );
            self.renderer = Some(renderer);
            self.window = Some(window);
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(16),
        ));
        Ok(())
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) -> Result<(), PlatformError> {
        let Some(window) = self.window.as_ref() else {
            return Ok(());
        };
        if window.id() != window_id {
            return Ok(());
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let elapsed = now.saturating_duration_since(self.last_frame);
                self.last_frame = now;
                let report = self
                    .simulation
                    .advance(elapsed)
                    .map_err(Self::report_error)?;
                self.frame_count = self.frame_count.saturating_add(1);
                if !report.script_diagnostics.is_empty() {
                    tracing::warn!(
                        diagnostics = report.script_diagnostics.len(),
                        frame = self.frame_count,
                        "runtime scripts reported diagnostics"
                    );
                }
                if let Some(renderer) = self.renderer.as_mut() {
                    match renderer
                        .render_clear_frame([0.035, 0.055, 0.085, 1.0])
                        .map_err(Self::report_error)?
                    {
                        WindowFrameResult::Presented => {
                            self.presented_frame_count =
                                self.presented_frame_count.saturating_add(1);
                            if self.presented_frame_count == 1 {
                                tracing::info!("first Vulkan frame submitted and presented");
                            }
                        }
                        WindowFrameResult::Recreated => {
                            tracing::debug!("Vulkan swapchain recreated");
                        }
                        WindowFrameResult::Suspended | WindowFrameResult::Skipped => {}
                    }
                }
            }
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer
                        .resize([size.width, size.height])
                        .map_err(Self::report_error)?;
                }
                tracing::debug!(
                    width = size.width,
                    height = size.height,
                    minimized = self.minimized,
                    "runtime window resized"
                );
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let (Some(window), Some(renderer)) =
                    (self.window.as_ref(), self.renderer.as_mut())
                {
                    let size = window.inner_size();
                    self.minimized = size.width == 0 || size.height == 0;
                    renderer
                        .resize([size.width, size.height])
                        .map_err(Self::report_error)?;
                }
                tracing::debug!("runtime window scale factor changed");
            }
            _ => {}
        }
        Ok(())
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) -> Result<(), PlatformError> {
        if self.minimized {
            event_loop.set_control_flow(ControlFlow::Wait);
        } else if let Some(window) = self.window.as_ref() {
            window.request_redraw();
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(16),
            ));
        }
        Ok(())
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        let diagnostics = self.simulation.shutdown();
        tracing::info!(
            simulation_frames = self.frame_count,
            presented_frames = self.presented_frame_count,
            shutdown_diagnostics = diagnostics.len(),
            "runtime simulation shut down"
        );
        self.renderer.take();
        self.window.take();
    }
}

fn print_help() {
    println!(
        "Z Ideal Runtime
         Usage:
           z-ideal-runtime-app [--scene <scene.json>] [--scripts <cooked-package-directory>]
           z-ideal-runtime-app --help

         Options:
           --scene    Load a versioned ECS scene document before starting the event loop.
           --scripts  Mount a verified cooked Lua script package before loading the scene.
"
    );
}

fn main() -> ExitCode {
    if let Err(error) = z_ideal_core::logging::initialize_logging(None) {
        eprintln!("failed to initialize logging: {error}");
        return ExitCode::FAILURE;
    }

    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        print_help();
        return ExitCode::SUCCESS;
    }

    let result = LaunchConfig::parse(args)
        .map_err(PlatformError::Application)
        .and_then(|config| GameRuntime::new(config).map_err(PlatformError::Application))
        .and_then(PlatformEventLoop::run);
    match result {
        Ok(()) => {
            tracing::info!("Z Ideal runtime exited cleanly");
            ExitCode::SUCCESS
        }
        Err(error) => {
            tracing::error!(%error, "Z Ideal runtime failed");
            eprintln!("Z Ideal runtime failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GameRuntime, LaunchConfig};
    use std::{ffi::OsString, time::Duration};

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_optional_scene_and_script_package_paths() {
        assert_eq!(
            LaunchConfig::parse(args(&[
                "--scene",
                "build/scene.json",
                "--scripts",
                "build/scripts"
            ]))
            .expect("parse launch config"),
            LaunchConfig {
                scene: Some("build/scene.json".into()),
                scripts: Some("build/scripts".into()),
            }
        );
    }

    #[test]
    fn rejects_missing_duplicate_and_unknown_options() {
        assert!(LaunchConfig::parse(args(&["--scene"])).is_err());
        assert!(LaunchConfig::parse(args(&["--scene", "a.json", "--scene", "b.json"])).is_err());
        assert!(LaunchConfig::parse(args(&["--unknown", "value"])).is_err());
    }

    #[test]
    fn runtime_starts_with_owned_simulation_and_no_native_window() {
        let mut runtime =
            GameRuntime::new(LaunchConfig::default()).expect("initialize game runtime");
        assert!(runtime.window.is_none());
        assert!(runtime.renderer.is_none());
        assert_eq!(runtime.frame_count, 0);
        assert_eq!(runtime.presented_frame_count, 0);
        assert!(!runtime.minimized);
        let report = runtime
            .simulation
            .advance(Duration::ZERO)
            .expect("advance initial simulation");
        assert!(report.script_diagnostics.is_empty());
        assert_eq!(runtime.simulation.shutdown().len(), 0);
    }
}
