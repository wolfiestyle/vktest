use ash::vk;
use std::mem::offset_of;

pub trait TypeFormat: Copy {
    const VK_FORMAT: vk::Format;
    const VK_WIDTH: u32;
}

#[cfg(any(feature = "gltf", feature = "egui"))]
pub trait TypeFormatNorm: Copy {
    const VK_FORMAT: vk::Format;
    const VK_WIDTH: u32;
}

macro_rules! impl_format {
    ($type:ty, $width:expr, $val:expr) => {
        impl TypeFormat for $type {
            const VK_FORMAT: vk::Format = $val;
            const VK_WIDTH: u32 = $width;
        }
    };
    (norm $type:ty, $width:expr, $val:expr) => {
        #[cfg(any(feature = "gltf", feature = "egui"))]
        impl TypeFormatNorm for $type {
            const VK_FORMAT: vk::Format = $val;
            const VK_WIDTH: u32 = $width;
        }
    };
}

impl_format!(f32, 1, vk::Format::R32_SFLOAT);
impl_format!([f32; 1], 1, vk::Format::R32_SFLOAT);
impl_format!([f32; 2], 1, vk::Format::R32G32_SFLOAT);
impl_format!([f32; 3], 1, vk::Format::R32G32B32_SFLOAT);
impl_format!([f32; 4], 1, vk::Format::R32G32B32A32_SFLOAT);

impl_format!(u8, 1, vk::Format::R8_UINT);
impl_format!([u8; 1], 1, vk::Format::R8_UINT);
impl_format!([u8; 2], 1, vk::Format::R8G8_UINT);
impl_format!([u8; 3], 1, vk::Format::R8G8B8_UINT);
impl_format!([u8; 4], 1, vk::Format::R8G8B8A8_UINT);

impl_format!(u16, 1, vk::Format::R16_UINT);
impl_format!([u16; 1], 1, vk::Format::R16_UINT);
impl_format!([u16; 2], 1, vk::Format::R16G16_UINT);
impl_format!([u16; 3], 1, vk::Format::R16G16B16_UINT);
impl_format!([u16; 4], 1, vk::Format::R16G16B16A16_UINT);

impl_format!(u32, 1, vk::Format::R32_UINT);
impl_format!([u32; 1], 1, vk::Format::R32_UINT);
impl_format!([u32; 2], 1, vk::Format::R32G32_UINT);
impl_format!([u32; 3], 1, vk::Format::R32G32B32_UINT);
impl_format!([u32; 4], 1, vk::Format::R32G32B32A32_UINT);

impl_format!(i8, 1, vk::Format::R8_SINT);
impl_format!([i8; 1], 1, vk::Format::R8_SINT);
impl_format!([i8; 2], 1, vk::Format::R8G8_SINT);
impl_format!([i8; 3], 1, vk::Format::R8G8B8_SINT);
impl_format!([i8; 4], 1, vk::Format::R8G8B8A8_SINT);

impl_format!(i16, 1, vk::Format::R16_SINT);
impl_format!([i16; 1], 1, vk::Format::R16_SINT);
impl_format!([i16; 2], 1, vk::Format::R16G16_SINT);
impl_format!([i16; 3], 1, vk::Format::R16G16B16_SINT);
impl_format!([i16; 4], 1, vk::Format::R16G16B16A16_SINT);

impl_format!(i32, 1, vk::Format::R32_SINT);
impl_format!([i32; 1], 1, vk::Format::R32_SINT);
impl_format!([i32; 2], 1, vk::Format::R32G32_SINT);
impl_format!([i32; 3], 1, vk::Format::R32G32B32_SINT);
impl_format!([i32; 4], 1, vk::Format::R32G32B32A32_SINT);

impl_format!(norm u8, 1, vk::Format::R8_UNORM);
impl_format!(norm [u8; 1], 1, vk::Format::R8_UNORM);
impl_format!(norm [u8; 2], 1, vk::Format::R8G8_UNORM);
impl_format!(norm [u8; 3], 1, vk::Format::R8G8B8_UNORM);
impl_format!(norm [u8; 4], 1, vk::Format::R8G8B8A8_UNORM);

impl_format!(norm u16, 1, vk::Format::R16_UNORM);
impl_format!(norm [u16; 1], 1, vk::Format::R16_UNORM);
impl_format!(norm [u16; 2], 1, vk::Format::R16G16_UNORM);
impl_format!(norm [u16; 3], 1, vk::Format::R16G16B16_UNORM);
impl_format!(norm [u16; 4], 1, vk::Format::R16G16B16A16_UNORM);

impl_format!(norm i8, 1, vk::Format::R8_SNORM);
impl_format!(norm [i8; 1], 1, vk::Format::R8_SNORM);
impl_format!(norm [i8; 2], 1, vk::Format::R8G8_SNORM);
impl_format!(norm [i8; 3], 1, vk::Format::R8G8B8_SNORM);
impl_format!(norm [i8; 4], 1, vk::Format::R8G8B8A8_SNORM);

impl_format!(norm i16, 1, vk::Format::R16_SNORM);
impl_format!(norm [i16; 1], 1, vk::Format::R16_SNORM);
impl_format!(norm [i16; 2], 1, vk::Format::R16G16_SNORM);
impl_format!(norm [i16; 3], 1, vk::Format::R16G16B16_SNORM);
impl_format!(norm [i16; 4], 1, vk::Format::R16G16B16A16_SNORM);

#[cfg(feature = "egui")]
impl_format!(egui::Pos2, 1, vk::Format::R32G32_SFLOAT);
#[cfg(feature = "egui")]
impl_format!(norm egui::Color32, 1, vk::Format::R8G8B8A8_UNORM);

pub trait IndexInput: Copy {
    const VK_INDEX_TYPE: vk::IndexType;
}

impl IndexInput for u16 {
    const VK_INDEX_TYPE: vk::IndexType = vk::IndexType::UINT16;
}

impl IndexInput for u32 {
    const VK_INDEX_TYPE: vk::IndexType = vk::IndexType::UINT32;
}

pub trait VertexInput: Copy {
    fn binding_desc(binding: u32) -> vk::VertexInputBindingDescription;
    fn attr_desc(binding: u32) -> Vec<vk::VertexInputAttributeDescription>;
}

macro_rules! impl_vertex {
    (tuple : $($name:ident $idx:tt),+) => {
        impl<$($name: TypeFormat),+> VertexInput for ($($name,)+) {
            impl_vertex!(@binding_desc);

            #[allow(unused_assignments)]
            fn attr_desc(binding: u32) -> Vec<vk::VertexInputAttributeDescription> {
                let mut i = 0;
                vec![$({
                    let location = i;
                    i += $name::VK_WIDTH;
                    vk::VertexInputAttributeDescription {
                        binding,
                        location,
                        format: $name::VK_FORMAT,
                        offset: offset_of!(Self, $idx) as _,
                    }
                }),+]
            }
        }
    };

    (struct $name:ty : $($field:ident $($option:ident)?),+) => {
        impl VertexInput for $name {
            impl_vertex!(@binding_desc);

            #[allow(unused_assignments)]
            fn attr_desc(binding: u32) -> Vec<vk::VertexInputAttributeDescription> {
                let mut i = 0;
                vec![$({
                    let (format, width) = impl_vertex!(@get_format $field $($option)?);
                    let location = i;
                    i += width;
                    vk::VertexInputAttributeDescription {
                        binding,
                        location,
                        format,
                        offset: offset_of!(Self, $field) as _,
                    }
                }),+]
            }
        }
    };

    (@get_format $field:ident) => {
        Self::lens_format(|v| &v.$field)
    };

    (@get_format $field:ident norm) => {
        Self::lens_format_norm(|v| &v.$field)
    };

    (@binding_desc) => {
        fn binding_desc(binding: u32) -> vk::VertexInputBindingDescription {
            vk::VertexInputBindingDescription {
                binding,
                stride: std::mem::size_of::<Self>() as _,
                input_rate: vk::VertexInputRate::VERTEX,
            }
        }
    };
}

impl_vertex!(tuple: A 0);
impl_vertex!(tuple: A 0, B 1);
impl_vertex!(tuple: A 0, B 1, C 2);
impl_vertex!(tuple: A 0, B 1, C 2, D 3);
impl_vertex!(tuple: A 0, B 1, C 2, D 3, E 4);
impl_vertex!(tuple: A 0, B 1, C 2, D 3, E 4, F 5);

#[cfg(feature = "egui")]
impl_vertex!(struct egui::epaint::Vertex: pos, uv, color norm);

#[cfg(feature = "gltf")]
impl_vertex!(struct gltf_import::Vertex:
    position,
    normal norm,
    tangent norm,
    texcoord0,
    texcoord1,
    color norm
);

#[cfg(any(feature = "gltf", feature = "egui"))]
trait LensFormat {
    #[inline(always)]
    fn lens_format<T: TypeFormat, F: for<'a> FnOnce(&'a Self) -> &'a T>(_: F) -> (vk::Format, u32) {
        (T::VK_FORMAT, T::VK_WIDTH)
    }

    #[inline(always)]
    fn lens_format_norm<T: TypeFormatNorm, F: for<'a> FnOnce(&'a Self) -> &'a T>(_: F) -> (vk::Format, u32) {
        (T::VK_FORMAT, T::VK_WIDTH)
    }
}

#[cfg(any(feature = "gltf", feature = "egui"))]
impl<T> LensFormat for T {}

#[cfg(all(test, any(feature = "gltf", feature = "egui")))]
mod tests {
    use super::*;
    use vk::Format;

    fn assert_vertex_layout<V: VertexInput>(expected: &[(Format, usize)]) {
        let binding = V::binding_desc(2);
        assert_eq!(binding.binding, 2);
        assert_eq!(binding.stride as usize, size_of::<V>());
        assert_eq!(binding.input_rate, vk::VertexInputRate::VERTEX);

        let attributes = V::attr_desc(binding.binding);
        assert_eq!(attributes.len(), expected.len());
        for (location, (attribute, &(format, offset))) in attributes.iter().zip(expected).enumerate() {
            assert_eq!(attribute.binding, binding.binding);
            assert_eq!(attribute.location as usize, location);
            assert_eq!(attribute.format, format, "attribute at location {location}");
            assert_eq!(attribute.offset as usize, offset, "attribute at location {location}");
        }
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn describes_pbr_vertex_attributes_in_shader_location_order() {
        use gltf_import::Vertex;

        assert_vertex_layout::<Vertex>(&[
            (Format::R32G32B32_SFLOAT, offset_of!(Vertex, position)),
            (Format::R16G16B16A16_SNORM, offset_of!(Vertex, normal)),
            (Format::R16G16B16A16_SNORM, offset_of!(Vertex, tangent)),
            (Format::R32G32_SFLOAT, offset_of!(Vertex, texcoord0)),
            (Format::R32G32_SFLOAT, offset_of!(Vertex, texcoord1)),
            (Format::R8G8B8A8_UNORM, offset_of!(Vertex, color)),
        ]);
    }

    #[cfg(feature = "egui")]
    #[test]
    fn describes_ui_vertex_attributes_in_shader_location_order() {
        use egui::epaint::Vertex;

        assert_vertex_layout::<Vertex>(&[
            (Format::R32G32_SFLOAT, offset_of!(Vertex, pos)),
            (Format::R32G32_SFLOAT, offset_of!(Vertex, uv)),
            (Format::R8G8B8A8_UNORM, offset_of!(Vertex, color)),
        ]);
    }
}
