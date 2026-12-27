
struct Uniforms {
    width: u32,
    height: u32,
    packed_draw_len: u32,
    draw_index_capacity: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> packed_draw: array<u32>;
@group(0) @binding(2) var<storage, read> tile_counts: array<u32>;
@group(0) @binding(3) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> tile_draw_indices: array<u32>;
@group(0) @binding(5) var out_texture: texture_storage_2d<bgra8unorm, write>;

fn over(a: vec4f, b: vec4f) -> vec4f {
    let alpha = a.a + b.a * (1.0 - a.a);

    var rgb = vec3f(0, 0, 0);
    if (alpha != 0.0) {
        rgb = (a.rgb * a.a + b.rgb * b.a * (1.0 - a.a)) / alpha;
    }

    return vec4f(rgb, alpha);
}

struct CircleCmd {
    pos: vec2f,
    radius: f32,
    col: vec4f,
}

struct RectCmd {
    // top left
    pos: vec2f,
    // width, height
    dim: vec2f,
    corner_radius: f32,
    col: vec4f,
}

const TAG_CIRCLE = 1u;
const TAG_RECT = 2u;

const CIRCLE_CMD_SIZE = 4u;
const RECT_CMD_SIZE = 6u;

fn decode_col(packed_col: u32) -> vec4f {
    return unpack4x8unorm(packed_col).wzyx;
}

fn decode_circle(offset: u32) -> CircleCmd {
    return CircleCmd(
        vec2f(
            bitcast<f32>(packed_draw[offset + 0]),
            bitcast<f32>(packed_draw[offset + 1]),
        ),
        bitcast<f32>(packed_draw[offset + 2]),
        decode_col(packed_draw[offset + 3]),
    );
}

fn decode_rect(offset: u32) -> RectCmd {
    return RectCmd(
        vec2f(
            bitcast<f32>(packed_draw[offset + 0]),
            bitcast<f32>(packed_draw[offset + 1]),
        ),
        vec2f(
            bitcast<f32>(packed_draw[offset + 2]),
            bitcast<f32>(packed_draw[offset + 3]),
        ),
        bitcast<f32>(packed_draw[offset + 4]),
        decode_col(packed_draw[offset + 5]),
    );
}

fn circle_sdf(c_pos: vec2f, c_radius: f32, p: vec2f) -> f32 {
    return distance(c_pos, p) - c_radius;
}

fn rect_sdf(r_pos: vec2f, r_dim: vec2f, r_radius: f32, input_p: vec2f) -> f32 {
    let b = 0.5 * r_dim;
    let p = input_p - r_pos - b;

    let q = abs(p) - b + r_radius;
    return min(max(q.x,q.y),0.0) + length(max(q,vec2f(0.0, 0.0))) - r_radius;
}

@compute
@workgroup_size(16, 16)
fn fine_raster(
    @builtin(global_invocation_id) global_id: vec3u,
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(local_invocation_id) local_id: vec3u,
) {
    if (global_id.x >= u.width || global_id.y >= u.height) {
        return;
    }

    let tile_index = workgroup_id.y * ((u.width + 15) / 16) + workgroup_id.x;
    let draw_count = tile_counts[tile_index];
    var index_offset = tile_offsets[tile_index];

    let pixel_pos = vec2f(
        f32(global_id.x) + 0.5,
        f32(global_id.y) + 0.5,
    );

    var col = vec4f(0, 0.05, 0.1, 1);

    var running_col = vec4f(0);
    var running_dist = 1e9;
    var prev_obj_id = 0u;
    var first_object = true;

    for (var i = 0u; i < draw_count; i++) {
        if (index_offset >= u.draw_index_capacity) { 
            break;
        }

        var offset = tile_draw_indices[index_offset];
        index_offset++;

        if (offset > u.packed_draw_len) { 
            continue;
        }

        let tag = packed_draw[offset] & 0xff;
        let cur_id = (packed_draw[offset] >> 8) & 0xffffff;
        offset++;

        if (!first_object && cur_id != prev_obj_id) {
            const smoothing = 0.573896787348;
            running_col.a *= smoothstep(smoothing, -smoothing, running_dist);
            col = over(running_col, col);

            running_col = vec4f(0, 0, 0, 0);
            running_dist = 1e9;
        }

        first_object = false;
        prev_obj_id = cur_id;

        var cur_dist = 1e9;
        switch (tag) {
            case TAG_CIRCLE: {
                let circle = decode_circle(offset);
                offset += CIRCLE_CMD_SIZE;

                running_col = circle.col;
                cur_dist = circle_sdf(circle.pos, circle.radius, pixel_pos);
            }

            case TAG_RECT: {
                let rect = decode_rect(offset);
                offset += RECT_CMD_SIZE;

                running_col = rect.col;
                cur_dist = rect_sdf(
                    rect.pos, rect.dim, rect.corner_radius,
                    pixel_pos
                );
            }

            default: {}
        }

        running_dist = min(running_dist, cur_dist);
    }

    if (draw_count > 0) {
        const smoothing = 0.573896787348;
        running_col.a *= smoothstep(smoothing, -smoothing, running_dist);
        col = over(running_col, col);
    }

    textureStore(out_texture, global_id.xy, col);
}

