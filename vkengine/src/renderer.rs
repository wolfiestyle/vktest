use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{VkBuffer, VulkanDevice};
use crate::engine::{CmdBufferRing, DrawPayload, UploadBuffer, VulkanEngine};
use crate::pipeline::{Pipeline, PipelineMode, Shader};
use crate::texture::Texture;
use crate::types::VulkanResult;
use crate::vertex::{IndexInput, VertexInput};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
use glam::{Affine3A, Mat3, Mat4, Vec3, Vec4};
use gltf_import::LightType;
use inline_spirv::include_spirv;
use std::marker::PhantomData;
use std::mem::size_of;
use std::slice;
use std::sync::Arc;

#[derive(Debug)]
pub struct MeshRenderer<V> {
    device: Arc<VulkanDevice>,
    push_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    push_constants: vk::PushConstantRange,
    shader: Shader,
    pipeline: Pipeline,
    vertex_buffer: VkBuffer,
    index_buffer: VkBuffer,
    index_type: vk::IndexType,
    cmd_buffers: CmdBufferRing,
    obj_uniforms: UploadBuffer,
    pub model: Affine3A,
    _p: PhantomData<V>,
}

impl<V: VertexInput> MeshRenderer<V> {
    pub fn new<I>(engine: &VulkanEngine, vertices: &[V], indices: &[I], transform: Affine3A) -> VulkanResult<Self>
    where
        V: bytemuck::NoUninit,
        I: IndexInput + bytemuck::NoUninit,
    {
        let device = engine.device.clone();

        let shader = Shader::new(
            &device,
            include_spirv!("src/shaders/pbr.vert.glsl", vert, glsl),
            include_spirv!("src/shaders/pbr.frag.glsl", frag, glsl),
        )?;
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let push_desc_layout = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&[
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .immutable_samplers(slice::from_ref(&sampler)),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .immutable_samplers(slice::from_ref(&sampler)),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .immutable_samplers(slice::from_ref(&sampler)),
            ])
            .create_owned(&device)?;
        device.debug(|d| d.set_object_name(*push_desc_layout, "MeshRenderer push desc layout"));
        let push_constants = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: size_of::<MaterialData>() as _,
        };
        let pipeline = Pipeline::builder_graphics(&shader)
            .vertex_input::<V>()
            .descriptor_layouts(&[*push_desc_layout, engine.pbr_desc_layout()])
            .push_constants(slice::from_ref(&push_constants))
            .render_to_swapchain(&engine.swapchain)
            .build(engine)?;

        let vertex_buffer = device.create_buffer_from_data(vertices, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        let index_buffer = device.create_buffer_from_data(indices, vk::BufferUsageFlags::INDEX_BUFFER)?;

        let cmd_buffers = CmdBufferRing::new(&device)?;

        let obj_uniforms = UploadBuffer::new(
            &device,
            size_of::<ObjectUniforms>() as _,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "MeshRenderer object uniforms",
        )?;

        Ok(Self {
            device,
            push_desc_layout,
            push_constants,
            shader,
            pipeline,
            vertex_buffer,
            index_buffer,
            index_type: I::VK_INDEX_TYPE,
            cmd_buffers,
            obj_uniforms,
            model: transform,
            _p: PhantomData,
        })
    }

    pub fn render(
        &mut self, engine: &VulkanEngine, submeshes: &[MeshRenderData], irrmap: &Texture, prefmap: &Texture, brdf_lut: &Texture,
    ) -> VulkanResult<DrawPayload> {
        let cmd_buffer = self.cmd_buffers.get_current_buffer(engine)?;
        engine.begin_secondary_draw_commands(cmd_buffer, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;

        let ubo = self.calc_uniforms(engine);
        self.obj_uniforms.map(engine)?.write_object(&ubo, 0);

        unsafe {
            // object
            self.device
                .debug(|d| d.cmd_begin_label(cmd_buffer, "3D object", [0.2, 0.6, 0.4, 1.0]));
            self.device
                .cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::GRAPHICS, *self.pipeline);
            self.device.cmd_set_viewport(cmd_buffer, 0, &[engine.swapchain.viewport()]);
            self.device.cmd_set_scissor(cmd_buffer, 0, &[engine.swapchain.extent_rect()]);
            let obj_buffer_info = self.obj_uniforms.descriptor(engine);
            let light_buffer_info = engine.light_buffer.descriptor(engine);
            self.device.pushdesc_fn.cmd_push_descriptor_set(
                cmd_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                *self.pipeline.layout,
                0,
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(slice::from_ref(&obj_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(slice::from_ref(&light_buffer_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&irrmap.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&prefmap.info)),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&brdf_lut.info)),
                ],
            );
            self.device
                .cmd_bind_vertex_buffers(cmd_buffer, 0, slice::from_ref(&*self.vertex_buffer), &[0]);
            self.device
                .cmd_bind_index_buffer(cmd_buffer, self.index_buffer.handle, 0, self.index_type);

            for submesh in submeshes {
                self.device.cmd_bind_descriptor_sets(
                    cmd_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    *self.pipeline.layout,
                    1,
                    slice::from_ref(&submesh.descriptor),
                    &[],
                );
                self.device.cmd_push_constants(
                    cmd_buffer,
                    *self.pipeline.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&submesh.material_data),
                );
                self.device.cmd_draw_indexed(
                    cmd_buffer,
                    submesh.index_count,
                    1,
                    submesh.index_offset,
                    submesh.vertex_offset as _,
                    0,
                );
            }

            self.device.debug(|d| d.cmd_end_label(cmd_buffer));
        }

        Ok(DrawPayload::new(engine.end_secondary_draw_commands(cmd_buffer)?))
    }

    fn calc_uniforms(&self, engine: &VulkanEngine) -> ObjectUniforms {
        let linear_model = Mat3::from(self.model.matrix3);
        let normal_matrix = linear_model
            .try_inverse()
            .map(|inverse| inverse.transpose())
            .unwrap_or(linear_model);
        ObjectUniforms {
            mvp: engine.view_proj * self.model,
            model: self.model.into(),
            normal_matrix: Mat4::from_mat3(normal_matrix),
            view_pos: engine.camera.position,
            num_lights: engine.uploaded_light_count,
        }
    }

    pub fn rebuild_pipeline(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        let pipeline = Pipeline::builder_graphics(&self.shader)
            .vertex_input::<V>()
            .descriptor_layouts(&[*self.push_desc_layout, engine.pbr_desc_layout()])
            .push_constants(slice::from_ref(&self.push_constants))
            .render_to_swapchain(&engine.swapchain)
            .build(engine)?;
        self.pipeline = pipeline;
        Ok(())
    }
}

impl<V> Drop for MeshRenderer<V> {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MeshRenderData {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_offset: u32,
    pub descriptor: vk::DescriptorSet,
    pub material_data: MaterialData,
}

impl MeshRenderData {
    pub fn from_gltf(prims: &gltf_import::Primitives, material: &gltf_import::Material, descriptor: vk::DescriptorSet) -> Self {
        Self {
            index_offset: prims.index_offset,
            index_count: prims.index_count,
            vertex_offset: prims.vertex_offset,
            descriptor,
            material_data: MaterialData::from_gltf(material),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightData {
    pub pos: Vec3,
    pub type_: f32, // 0 = directional, 1 = point/spot
    pub direction: Vec3,
    pub spot_scale: f32,
    pub color: Vec3,
    pub spot_offset: f32,
}

impl LightData {
    pub fn point(pos: Vec3, color: Vec3) -> Self {
        Self {
            pos,
            type_: 1.0,
            color,
            ..Default::default()
        }
    }

    pub fn directional(direction: Vec3, color: Vec3) -> Self {
        Self {
            type_: 0.0,
            direction,
            color,
            ..Default::default()
        }
    }

    pub fn spot(pos: Vec3, direction: Vec3, color: Vec3, inner_angle: f32, outer_angle: f32) -> Self {
        let [spot_scale, spot_offset] = Self::calc_spot(inner_angle, outer_angle);
        Self {
            pos,
            type_: 1.0,
            direction,
            spot_scale,
            color,
            spot_offset,
        }
    }

    fn calc_spot(inner_angle: f32, outer_angle: f32) -> [f32; 2] {
        let spot_scale = 1.0 / f32::max(0.001, inner_angle.cos() - outer_angle.cos());
        let spot_offset = -outer_angle.cos() * spot_scale;
        [spot_scale, spot_offset]
    }

    pub fn from_gltf(light: &gltf_import::Light, node: &gltf_import::Node) -> Self {
        let pos = Vec3::from(node.transform.translation);
        let direction = node.transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let color = Vec3::from(light.color);
        match light.type_ {
            LightType::Directional => LightData {
                pos,
                type_: 0.0,
                direction,
                color: color * (light.intensity / 683.0), //FIXME: need physical units (blender sets a light with intensity 1 to this value)
                ..Default::default()
            },
            LightType::Point => LightData {
                pos,
                type_: 1.0,
                direction,
                color: color * light.intensity,
                ..Default::default()
            },
            LightType::Spot { inner_angle, outer_angle } => {
                LightData::spot(pos, direction, color * light.intensity, inner_angle, outer_angle)
            }
        }
    }

    pub fn is_directional(&self) -> bool {
        self.type_ == 0.0
    }

    pub fn is_point(&self) -> bool {
        self.type_ != 0.0 && self.spot_scale == 0.0
    }

    pub fn is_spot(&self) -> bool {
        self.spot_scale != 0.0
    }

    pub fn set_type(&mut self, type_: gltf_import::LightType) {
        match type_ {
            LightType::Directional => {
                self.type_ = 0.0;
                self.spot_scale = 0.0;
                self.spot_offset = 1.0;
                if self.direction == Vec3::ZERO {
                    self.direction = Vec3::NEG_Y;
                }
            }
            LightType::Point => {
                self.type_ = 1.0;
                self.spot_scale = 0.0;
                self.spot_offset = 1.0;
            }
            LightType::Spot { inner_angle, outer_angle } => {
                let [scale, offset] = Self::calc_spot(inner_angle, outer_angle);
                self.type_ = 1.0;
                self.spot_scale = scale;
                self.spot_offset = offset;
                if self.direction == Vec3::ZERO {
                    self.direction = Vec3::NEG_Y;
                }
            }
        }
    }
}

impl Default for LightData {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            type_: 1.0,
            direction: Vec3::NEG_Y,
            spot_scale: 0.0,
            color: Vec3::ONE,
            spot_offset: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct ObjectUniforms {
    mvp: Mat4,
    model: Mat4,
    normal_matrix: Mat4,
    view_pos: Vec3,
    num_lights: u32,
}

const UV_BITS: u32 = 1;
const UV_MASK: u32 = (1 << UV_BITS) - 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct MaterialData {
    pub base_color: Vec4,
    pub base_pbr: Vec3,
    pub normal_scale: f32,
    pub emissive: Vec3,
    pub uv_sets: u32,
}

impl MaterialData {
    pub fn from_gltf(material: &gltf_import::Material) -> Self {
        let color_uv = material.color_tex.map(|tex| tex.uv_set & UV_MASK).unwrap_or_default();
        let metrough_uv = material.metallic_roughness_tex.map(|tex| tex.uv_set & UV_MASK).unwrap_or_default();
        let normal_uv = material.normal_tex.map(|tex| tex.uv_set & UV_MASK).unwrap_or_default();
        let emiss_uv = material.emissive_tex.map(|tex| tex.uv_set & UV_MASK).unwrap_or_default();
        let occl_uv = material.occlusion_tex.map(|tex| tex.uv_set & UV_MASK).unwrap_or_default();
        Self {
            base_color: material.base_color.into(),
            base_pbr: Vec3::new(material.occlusion_strength, material.roughness, material.metallic),
            normal_scale: material.normal_scale,
            emissive: material.emissive.into(),
            uv_sets: (color_uv)
                | (metrough_uv << UV_BITS)
                | (normal_uv << (UV_BITS * 2))
                | (emiss_uv << (UV_BITS * 3))
                | (occl_uv << (UV_BITS * 4)),
        }
    }
}

// Match the std140 UvTransform and MaterialUvTransforms in pbr.vert.glsl.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UvTransform {
    u: Vec4,
    v: Vec4,
}

impl UvTransform {
    fn from_gltf(texture: Option<gltf_import::TextureInfo>) -> Self {
        let transform = texture
            .map_or(gltf_import::UvTransform::IDENTITY, |texture| texture.transform)
            .affine();
        let [ux, vx] = transform.matrix2.x_axis.to_array();
        let [uy, vy] = transform.matrix2.y_axis.to_array();
        let [tx, ty] = transform.translation.to_array();
        Self {
            u: Vec4::new(ux, uy, tx, 0.0),
            v: Vec4::new(vx, vy, ty, 0.0),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct MaterialUvTransforms {
    base_color: UvTransform,
    metallic_roughness: UvTransform,
    normal: UvTransform,
    emissive: UvTransform,
    occlusion: UvTransform,
}

impl MaterialUvTransforms {
    pub(crate) fn from_gltf(material: &gltf_import::Material) -> Self {
        Self {
            base_color: UvTransform::from_gltf(material.color_tex),
            metallic_roughness: UvTransform::from_gltf(material.metallic_roughness_tex),
            normal: UvTransform::from_gltf(material.normal_tex),
            emissive: UvTransform::from_gltf(material.emissive_tex),
            occlusion: UvTransform::from_gltf(material.occlusion_tex),
        }
    }
}

pub struct SkyboxRenderer {
    device: Arc<VulkanDevice>,
    desc_layout: VkOwned<vk::DescriptorSetLayout>,
    push_constants: vk::PushConstantRange,
    shader: Shader,
    pipeline: Pipeline,
    cmd_buffers: CmdBufferRing,
    pub lod: f32,
}

impl SkyboxRenderer {
    pub fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let device = engine.device.clone();
        let shader = Shader::new(
            &device,
            include_spirv!("src/shaders/skybox.vert.glsl", vert, glsl),
            include_spirv!("src/shaders/skybox.frag.glsl", frag, glsl),
        )?;
        let sampler = engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?;
        let desc_layout = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&[vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler))])
            .create_owned(&device)?;
        device.debug(|d| d.set_object_name(*desc_layout, "SkyboxRenderer desc layout"));
        let push_constants = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<SkyboxParams>() as _);
        let pipeline = Pipeline::builder_graphics(&shader)
            .descriptor_layout(&desc_layout)
            .push_constants(slice::from_ref(&push_constants))
            .render_to_swapchain(&engine.swapchain)
            .mode(PipelineMode::Background)
            .build(engine)?;

        let cmd_buffers = CmdBufferRing::new(&device)?;

        Ok(Self {
            device,
            desc_layout,
            push_constants,
            shader,
            pipeline,
            cmd_buffers,
            lod: 0.0,
        })
    }

    pub fn render(&mut self, engine: &VulkanEngine, cubemap: &Texture) -> VulkanResult<DrawPayload> {
        let cmd_buffer = self.cmd_buffers.get_current_buffer(engine)?;
        engine.begin_secondary_draw_commands(cmd_buffer, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;

        let far_depth = if engine.reverse_depth { 0.0 } else { 1.0 };
        let params = SkyboxParams {
            viewproj_inv: (engine.projection * engine.camera.get_view_rotation()).inverse(),
            params: Vec4::new(self.lod, 0.0, far_depth, 0.0),
        };
        unsafe {
            // background
            self.device
                .debug(|d| d.cmd_begin_label(cmd_buffer, "Background", [0.2, 0.4, 0.6, 1.0]));
            self.device
                .cmd_bind_pipeline(cmd_buffer, vk::PipelineBindPoint::GRAPHICS, *self.pipeline);
            self.device.cmd_set_viewport(cmd_buffer, 0, &[engine.swapchain.viewport()]);
            self.device.cmd_set_scissor(cmd_buffer, 0, &[engine.swapchain.extent_rect()]);
            self.device.pushdesc_fn.cmd_push_descriptor_set(
                cmd_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                *self.pipeline.layout,
                0,
                &[vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(slice::from_ref(&cubemap.info))],
            );
            self.device.cmd_push_constants(
                cmd_buffer,
                *self.pipeline.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&params),
            );
            self.device.cmd_draw(cmd_buffer, 3, 1, 0, 0);
            self.device.debug(|d| d.cmd_end_label(cmd_buffer));
        }

        Ok(DrawPayload::new(engine.end_secondary_draw_commands(cmd_buffer)?))
    }

    pub fn rebuild_pipeline(&mut self, engine: &VulkanEngine) -> VulkanResult<()> {
        let pipeline = Pipeline::builder_graphics(&self.shader)
            .descriptor_layout(&self.desc_layout)
            .push_constants(slice::from_ref(&self.push_constants))
            .render_to_swapchain(&engine.swapchain)
            .mode(PipelineMode::Background)
            .build(engine)?;
        self.pipeline = pipeline;
        Ok(())
    }
}

impl Drop for SkyboxRenderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct SkyboxParams {
    viewproj_inv: Mat4,
    params: Vec4,
}

#[cfg(test)]
mod tests {
    use super::*;
    use gltf_import::{Material, TextureInfo};

    #[test]
    fn packs_mirrored_rotated_uvs_into_their_material_slot() {
        let material = Material {
            occlusion_tex: Some(TextureInfo {
                transform: gltf_import::UvTransform {
                    offset: [0.1, 0.2],
                    rotation: std::f32::consts::FRAC_PI_2,
                    scale: [-2.0, 3.0],
                },
                ..TextureInfo::new(9, 1)
            }),
            ..Material::DEFAULT
        };
        let transforms = MaterialUvTransforms::from_gltf(&material);
        assert_eq!(size_of::<MaterialUvTransforms>(), 5 * 32);

        let uv = Vec4::new(0.25, 0.5, 1.0, 0.0);
        for transform in [
            transforms.base_color,
            transforms.metallic_roughness,
            transforms.normal,
            transforms.emissive,
        ] {
            assert_eq!(transform.u.dot(uv), 0.25);
            assert_eq!(transform.v.dot(uv), 0.5);
        }
        assert!((transforms.occlusion.u.dot(uv) - 1.6).abs() < 1e-6);
        assert!((transforms.occlusion.v.dot(uv) - 0.7).abs() < 1e-6);
    }

    #[test]
    fn packs_each_material_texture_uv_set_into_its_shader_bit() {
        let uv1 = Some(TextureInfo::new(9, 1));
        for (material, expected) in [
            (Material::DEFAULT, 0b00000),
            (
                Material {
                    color_tex: uv1,
                    ..Material::DEFAULT
                },
                0b00001,
            ),
            (
                Material {
                    metallic_roughness_tex: uv1,
                    ..Material::DEFAULT
                },
                0b00010,
            ),
            (
                Material {
                    normal_tex: uv1,
                    ..Material::DEFAULT
                },
                0b00100,
            ),
            (
                Material {
                    emissive_tex: uv1,
                    ..Material::DEFAULT
                },
                0b01000,
            ),
            (
                Material {
                    occlusion_tex: uv1,
                    ..Material::DEFAULT
                },
                0b10000,
            ),
        ] {
            assert_eq!(MaterialData::from_gltf(&material).uv_sets, expected, "{material:?}");
        }
        let material = Material {
            color_tex: Some(TextureInfo::new(9, 0)),
            normal_tex: uv1,
            occlusion_tex: uv1,
            ..Material::DEFAULT
        };
        assert_eq!(MaterialData::from_gltf(&material).uv_sets, 0b10100);
    }

    #[test]
    fn spotlight_coefficients_map_outer_and_inner_cone_edges_to_zero_and_one() {
        let inner = 15.0_f32.to_radians();
        let outer = 35.0_f32.to_radians();
        let light = LightData::spot(Vec3::ZERO, Vec3::NEG_Z, Vec3::ONE, inner, outer);

        for (angle, expected) in [(outer, 0.0), (inner, 1.0)] {
            let weight = angle.cos() * light.spot_scale + light.spot_offset;
            assert!((weight - expected).abs() < 1e-5, "expected cone weight {expected}, got {weight}");
        }
    }

    #[test]
    fn spotlight_coefficients_remain_finite_when_cone_angles_coincide() {
        let angle = 25.0_f32.to_radians();
        let light = LightData::spot(Vec3::ZERO, Vec3::NEG_Z, Vec3::ONE, angle, angle);

        assert!(light.spot_scale.is_finite() && light.spot_scale > 0.0);
        assert!(light.spot_offset.is_finite());
    }
}
