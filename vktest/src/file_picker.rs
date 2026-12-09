use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use winit::event_loop::EventLoopProxy;
use winit::window::Window;

type FileDialog = Pin<Box<dyn Future<Output = Option<Vec<rfd::FileHandle>>>>>;

pub(crate) struct FilePicker {
    dialog: Option<FileDialog>,
    waker: Waker,
}

impl FilePicker {
    pub(crate) fn new(proxy: EventLoopProxy<()>) -> Self {
        Self {
            dialog: None,
            waker: Waker::from(Arc::new(WakeEventLoop(proxy))),
        }
    }

    pub(crate) fn open(&mut self, window: &Window, allow_environment: bool) {
        if self.dialog.is_some() {
            return;
        }
        let dialog = rfd::AsyncFileDialog::new().set_parent(window).set_title("Open scene assets");
        let dialog = if allow_environment {
            dialog.add_filter("Models and skyboxes", &["gltf", "glb", "exr", "hdr", "GLTF", "GLB", "EXR", "HDR"])
        } else {
            dialog.add_filter("Models", &["gltf", "glb", "GLTF", "GLB"])
        };
        self.dialog = Some(Box::pin(dialog.pick_files()));
        self.waker.wake_by_ref();
    }

    pub(crate) fn poll(&mut self) -> Option<Vec<PathBuf>> {
        let dialog = self.dialog.as_mut()?;
        let Poll::Ready(files) = dialog.as_mut().poll(&mut Context::from_waker(&self.waker)) else {
            return None;
        };
        self.dialog = None;
        files.map(|files| files.into_iter().map(PathBuf::from).collect())
    }
}

struct WakeEventLoop(EventLoopProxy<()>);

impl Wake for WakeEventLoop {
    fn wake(self: Arc<Self>) {
        let _ = self.0.send_event(());
    }
}
