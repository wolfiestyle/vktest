use ash::vk::{self, AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};

/// Layout and synchronization scope for one use of an image subresource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageState {
    pub layout: L,
    pub stages: S,
    pub access: A,
}

impl ImageState {
    pub const fn new(layout: L, stages: S, access: A) -> Self {
        Self { layout, stages, access }
    }
    pub const UNDEFINED: Self = Self::new(L::UNDEFINED, S::NONE, A::NONE);
    pub const PRESENT: Self = Self::new(L::PRESENT_SRC_KHR, S::NONE, A::NONE);
    pub const COPY_SRC: Self = Self::new(L::TRANSFER_SRC_OPTIMAL, S::COPY, A::TRANSFER_READ);
    pub const COPY_DST: Self = Self::new(L::TRANSFER_DST_OPTIMAL, S::COPY, A::TRANSFER_WRITE);
    pub const BLIT_SRC: Self = Self::new(L::TRANSFER_SRC_OPTIMAL, S::BLIT, A::TRANSFER_READ);
    pub const BLIT_DST: Self = Self::new(L::TRANSFER_DST_OPTIMAL, S::BLIT, A::TRANSFER_WRITE);
    pub const TRANSFER_DST: Self = Self::new(L::TRANSFER_DST_OPTIMAL, S::ALL_TRANSFER, A::TRANSFER_WRITE);
    pub const COMPUTE_STORAGE_WRITE: Self = Self::new(L::GENERAL, S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE);
    pub const COMPUTE_SAMPLED: Self = Self::new(L::SHADER_READ_ONLY_OPTIMAL, S::COMPUTE_SHADER, A::SHADER_SAMPLED_READ);
    pub const FRAGMENT_SAMPLED: Self = Self::new(L::SHADER_READ_ONLY_OPTIMAL, S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ);
    pub const SAMPLED: Self = Self::new(L::SHADER_READ_ONLY_OPTIMAL, S::ALL_COMMANDS, A::SHADER_SAMPLED_READ);
    pub const COLOR_ATTACHMENT: Self = Self::new(
        L::COLOR_ATTACHMENT_OPTIMAL,
        S::COLOR_ATTACHMENT_OUTPUT,
        A::from_raw(A::COLOR_ATTACHMENT_READ.as_raw() | A::COLOR_ATTACHMENT_WRITE.as_raw()),
    );
    pub const DEPTH_ATTACHMENT: Self = Self::new(
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        S::from_raw(S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw()),
        A::from_raw(A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()),
    );

    /// Matched exclusive ownership barriers. Submit the release before the
    /// acquire with an ALL_COMMANDS semaphore dependency between queues.
    pub(crate) fn ownership_transfer(
        self, dst: Self, image: vk::Image, range: vk::ImageSubresourceRange, from: u32, to: u32,
    ) -> (vk::ImageMemoryBarrier2<'static>, vk::ImageMemoryBarrier2<'static>) {
        debug_assert_ne!(from, to);
        let barrier = self
            .barrier_to(dst, image, range)
            .src_queue_family_index(from)
            .dst_queue_family_index(to);
        let release = barrier.dst_stage_mask(S::NONE).dst_access_mask(A::NONE);
        let acquire = barrier.src_stage_mask(S::NONE).src_access_mask(A::NONE);
        (release, acquire)
    }

    pub(crate) fn barrier_to(self, dst: Self, image: vk::Image, range: vk::ImageSubresourceRange) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(self.layout)
            .src_stage_mask(self.stages)
            .src_access_mask(self.access)
            .new_layout(dst.layout)
            .dst_stage_mask(dst.stages)
            .dst_access_mask(dst.access)
    }
}
