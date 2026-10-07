//! Progress of background tasks: state shared with the worker thread, and the
//! progress row (bar, stage, time left, cancel) drawn for it.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use egui::RichText;

/// Progress shared between a worker thread and the UI.
pub struct TaskProgress {
    /// Fraction done, in millionths.
    done: AtomicU32,
    /// Task-specific stage index (see each task's stage labels).
    stage: AtomicU8,
    cancel: AtomicBool,
    started: Instant,
    ctx: egui::Context,
}

impl TaskProgress {
    pub fn new(ctx: &egui::Context) -> Self {
        TaskProgress {
            done: AtomicU32::new(0),
            stage: AtomicU8::new(0),
            cancel: AtomicBool::new(false),
            started: Instant::now(),
            ctx: ctx.clone(),
        }
    }

    /// Record progress from the worker; returns `false` once cancelled.
    pub fn report(&self, stage: u8, fraction: f64) -> bool {
        let millionths = (fraction.clamp(0.0, 1.0) * 1e6) as u32;
        let before = self.done.swap(millionths, Ordering::Relaxed);
        let before_stage = self.stage.swap(stage, Ordering::Relaxed);
        // Repaint only on visible change (0.1%) to keep the UI thread idle.
        if millionths / 1000 != before / 1000 || stage != before_stage {
            self.ctx.request_repaint();
        }
        !self.cancelled()
    }

    pub fn fraction(&self) -> f32 {
        self.done.load(Ordering::Relaxed) as f32 / 1e6
    }

    pub fn stage(&self) -> u8 {
        self.stage.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Estimated time left, once there is enough progress to judge.
    pub fn remaining(&self) -> Option<Duration> {
        let f = self.fraction() as f64;
        let elapsed = self.elapsed().as_secs_f64();
        (f > 0.02 && f < 1.0 && elapsed > 1.0)
            .then(|| Duration::from_secs_f64(elapsed * (1.0 - f) / f))
    }
}

/// "8.3 s", "2 min 05 s".
pub fn fmt_duration(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s < 10.0 {
        format!("{s:.1} s")
    } else if s < 60.0 {
        format!("{s:.0} s")
    } else {
        let m = (s / 60.0).floor();
        format!("{m:.0} min {:02.0} s", s - m * 60.0)
    }
}

/// A progress row: the stage, a bar with the percentage, time left, and a
/// cancel button. Returns true when cancel was clicked.
pub fn progress_row(ui: &mut egui::Ui, p: &TaskProgress, stage: &str, bar_width: f32) -> bool {
    let mut cancel = false;
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            ui.add(
                egui::ProgressBar::new(p.fraction())
                    .desired_width(bar_width)
                    .show_percentage()
                    .animate(!p.cancelled()),
            );
            if p.cancelled() {
                ui.label(RichText::new("Stopping…").weak());
            } else if ui
                .button("Cancel")
                .on_hover_text("Stop; nothing already shown is lost")
                .clicked()
            {
                p.cancel();
                cancel = true;
            }
        });
        let time = match p.remaining() {
            Some(left) => format!("about {} left", fmt_duration(left)),
            None => fmt_duration(p.elapsed()),
        };
        ui.label(RichText::new(format!("{stage} · {time}")).weak());
    });
    cancel
}
