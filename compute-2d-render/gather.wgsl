
struct Uniforms {
    width: u32,
    height: u32,
    packed_draw_len: u32,
    draw_index_capacity: u32,
}

struct Globals {
    cur_tile_offset: atomic<u32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> g: Globals;
@group(0) @binding(2) var<storage, read> packed_draw: array<u32>;
@group(0) @binding(3) var<storage, read_write> tile_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> tile_draw_indices: array<u32>;

struct CircleCmd {
    pos: vec2f,
    radius: f32,
}

struct RectCmd {
    // top left
    pos: vec2f,
    // width, height
    dim: vec2f,
    corner_radius: f32,
}

const TAG_CIRCLE = 1u;
const TAG_RECT = 2u;

const CIRCLE_CMD_SIZE = 4u;
const RECT_CMD_SIZE = 6u;

fn decode_circle(offset: u32) -> CircleCmd {
    return CircleCmd(
        vec2f(
            bitcast<f32>(packed_draw[offset + 0]),
            bitcast<f32>(packed_draw[offset + 1]),
        ),
        bitcast<f32>(packed_draw[offset + 2]),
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
    );
}

fn rect_rect_collide(
    r0_pos: vec2f, r0_dim: vec2f,
    r1_pos: vec2f, r1_dim: vec2f,
) -> bool {
    return 
        (r0_pos.x < r1_pos.x + r1_dim.x) &&
        (r1_pos.x < r0_pos.x + r0_dim.x) &&
        (r0_pos.y < r1_pos.y + r1_dim.y) &&
        (r1_pos.y < r0_pos.y + r0_dim.y);
}

fn rect_sdf(r_pos: vec2f, r_dim: vec2f, input_p: vec2f) -> f32 {
    let b = 0.5 * r_dim;
    let p = input_p - r_pos - b;

    let q = abs(p) - b;
    return min(max(q.x,q.y),0.0) + length(max(q,vec2f(0.0, 0.0)));
}

fn rect_circle_collide(
    r_pos: vec2f, r_dim: vec2f,
    c_pos: vec2f, c_radius: f32,
) -> bool {
    return rect_sdf(r_pos, r_dim, c_pos) < c_radius;
}

var<workgroup> sh_tile_offsets: array<u32, 256>;
var<workgroup> sh_workgroup_offset: u32;

@compute
@workgroup_size(16, 16)
fn gather(
    @builtin(global_invocation_id) global_id: vec3u,
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(local_invocation_id) local_id: vec3u,
) {
    let in_bounds = 
        (global_id.x < ((u.width + 15) / 16)) && 
        (global_id.y < ((u.height + 15) / 16));

    const AA_OFFSET = vec2f(1, 1);
    let tile_rect_pos = vec2f(f32(global_id.x) * 16.0, f32(global_id.y) * 16.0) - AA_OFFSET;
    let tile_rect_dim = vec2f(16, 16) + 2 * AA_OFFSET;

    var num_collisions = 0u;
    var read_offset = 0u;
    while (in_bounds && read_offset < u.packed_draw_len) {
        let tag = packed_draw[read_offset] & 0xff;
        read_offset++;

        switch (tag) {
            case TAG_CIRCLE: {
                let circle = decode_circle(read_offset);
                read_offset += CIRCLE_CMD_SIZE;

                let colliding = rect_circle_collide(
                    tile_rect_pos, tile_rect_dim,
                    circle.pos, circle.radius
                );

                if (colliding) { num_collisions++; }
            }

            case TAG_RECT: {
                let rect = decode_rect(read_offset);
                read_offset += RECT_CMD_SIZE;

                let colliding = rect_rect_collide(
                    tile_rect_pos, tile_rect_dim,
                    rect.pos, rect.dim
                );

                if (colliding) { num_collisions++; }
            }

            default: {}
        }
    }

    let tile_id = local_id.y * 16 + local_id.x;
    var offset = num_collisions;
    sh_tile_offsets[tile_id] = offset;

    for (var i = 0u; i < firstTrailingBit(256u); i++) {
        workgroupBarrier();

        let backref_size = (1u << i);
        if (tile_id >= backref_size) {
            offset += sh_tile_offsets[tile_id - backref_size];
        }

        workgroupBarrier();

        sh_tile_offsets[tile_id] = offset;
    }

    workgroupBarrier();
    if (tile_id == 0) {
        sh_workgroup_offset = atomicAdd(
            &g.cur_tile_offset, 
            sh_tile_offsets[255]
        );
    }
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }

    var write_offset = sh_workgroup_offset + offset - num_collisions;
    let global_index = global_id.y * ((u.width + 15) / 16) + global_id.x;

    tile_counts[global_index] = num_collisions;
    tile_offsets[global_index] = write_offset;

    read_offset = 0u;
    while (in_bounds && read_offset < u.packed_draw_len) {
        let cmd_offset = read_offset;
        let tag = packed_draw[read_offset] & 0xff;
        read_offset++;

        var colliding = false;

        switch (tag) {
            case TAG_CIRCLE: {
                let circle = decode_circle(read_offset);
                read_offset += CIRCLE_CMD_SIZE;

                colliding = rect_circle_collide(
                    tile_rect_pos, tile_rect_dim,
                    circle.pos, circle.radius
                );
            }

            case TAG_RECT: {
                let rect = decode_rect(read_offset);
                read_offset += RECT_CMD_SIZE;

                colliding = rect_rect_collide(
                    tile_rect_pos, tile_rect_dim,
                    rect.pos, rect.dim
                );
            }

            default: {}
        }

        if (colliding && write_offset < u.draw_index_capacity) {
            tile_draw_indices[write_offset] = cmd_offset;
            write_offset++;
        }
    }
}
