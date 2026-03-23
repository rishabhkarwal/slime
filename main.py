from sys import exit
import numpy as np
import pygame
import moderngl

pygame.init()
clock = pygame.time.Clock()
fps = 60

WIDTH, HEIGHT = 1400, 700
pygame.display.set_mode([WIDTH, HEIGHT], pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME)

ctx = moderngl.create_context()

# up to 16
colours = [
    (0, 0, 15),       # background
    (1, 2, 30),
    (2, 4, 55),
    (3, 7, 85),
    (5, 10, 115),     # low intensity
    (6, 13, 140),
    (8, 16, 160),
    (9, 18, 175),
    (10, 20, 180),    # mid intensity
    (8, 55, 195),
    (6, 95, 210),
    (4, 140, 225),
    (2, 185, 240),    # high intensity
    (0, 210, 250),
    (0, 220, 255),    # peak intensity
    (180, 245, 255)   # absolute core
]

N = 10_000_000
speed = 1.5
turn_speed = 0.8
sensor_angle = np.pi / 4
sensor_distance = 12.0
decay_rate = 0.90
deposit_amount = 0.005

# algorithmic cheat: half-resolution diffusion maps
MAP_WIDTH = WIDTH // 2
MAP_HEIGHT = HEIGHT // 2

# gpu data set up
agents_data = np.zeros((N, 3), dtype=np.float32)
angles_init = np.random.uniform(0, np.pi * 2, N)
radii = np.random.uniform(0, min(HEIGHT, WIDTH) * 0.2, N)

agents_data[:, 0] = WIDTH / 2 + np.cos(angles_init) * radii  # x
agents_data[:, 1] = HEIGHT / 2 + np.sin(angles_init) * radii # y
agents_data[:, 2] = angles_init                              # angle

# send agent data to a gpu ssbo
agent_buffer = ctx.buffer(agents_data.tobytes())

trail_map = ctx.texture((MAP_WIDTH, MAP_HEIGHT), 1, dtype='f4')
trail_map_next = ctx.texture((MAP_WIDTH, MAP_HEIGHT), 1, dtype='f4')

trail_map.bind_to_image(0, read=True, write=True)
trail_map_next.bind_to_image(1, read=True, write=True)


# compute shaders
agent_shader_source = '''
#version 430
layout(local_size_x = 1024) in;

struct Agent {
    float x;
    float y;
    float angle;
};

layout(std430, binding = 0) buffer AgentBuffer {
    Agent agents[];
};

layout(r32f, binding = 0) uniform image2D trailMap;

uniform float sensor_distance;
uniform float sensor_angle;
uniform float turn_speed;
uniform float speed;
uniform float deposit_amount;
uniform int map_width;
uniform int map_height;
uniform int width;
uniform int height;
uniform uint frame;

// gpu pseudo-random number generator
uint hash(uint state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float random(inout uint state) {
    state = hash(state);
    return float(state) / 4294967295.0;
}

float sense(float a, float x, float y) {
    vec2 dir = vec2(cos(a), sin(a));
    // scale coordinates down to match the half-resolution map
    ivec2 pos = ivec2((x + dir.x * sensor_distance) * 0.5, (y + dir.y * sensor_distance) * 0.5);
    if (pos.x >= 0 && pos.x < map_width && pos.y >= 0 && pos.y < map_height) {
        return imageLoad(trailMap, pos).r;
    }
    return 0.0;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= agents.length()) return;

    Agent ag = agents[i];
    
    // dynamically derive seed without storing it in memory
    uint rng_state = hash(i) ^ hash(frame) ^ hash(floatBitsToUint(ag.x));

    float weight_forward = sense(ag.angle, ag.x, ag.y);
    float weight_left = sense(ag.angle + sensor_angle, ag.x, ag.y);
    float weight_right = sense(ag.angle - sensor_angle, ag.x, ag.y);

    float r = random(rng_state);

    if (weight_forward > weight_left && weight_forward > weight_right) {
        // pass
    } else if (weight_forward < weight_left && weight_forward < weight_right) {
        ag.angle += (r - 0.5) * 2.0 * turn_speed;
    } else if (weight_right > weight_left) {
        ag.angle -= r * turn_speed;
    } else if (weight_left > weight_right) {
        ag.angle += r * turn_speed;
    }

    ag.x += cos(ag.angle) * speed;
    ag.y += sin(ag.angle) * speed;

    if (ag.x < 0.0 || ag.x >= width || ag.y < 0.0 || ag.y >= height) {
        ag.x = clamp(ag.x, 0.0, width - 1.001);
        ag.y = clamp(ag.y, 0.0, height - 1.001);
        ag.angle = random(rng_state) * 6.283185307;
    }

    agents[i] = ag;

    // deposit into the half-resolution map
    ivec2 p = ivec2(ag.x * 0.5, ag.y * 0.5);
    float val = imageLoad(trailMap, p).r;
    imageStore(trailMap, p, vec4(min(1.0, val + deposit_amount), 0.0, 0.0, 0.0));
}
'''

blur_shader_source = '''
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(r32f, binding = 0) uniform image2D mapRead;
layout(r32f, binding = 1) uniform image2D mapWrite;

uniform float decay_rate;
uniform int map_width;
uniform int map_height;

// shared memory cache for fast 3x3 convolution
shared float tile[18][18];

void main() {
    ivec2 gPos = ivec2(gl_GlobalInvocationID.xy);
    ivec2 lPos = ivec2(gl_LocalInvocationID.xy) + ivec2(1, 1);

    // load center pixel into local cache
    tile[lPos.y][lPos.x] = imageLoad(mapRead, gPos).r;

    // load edge halos
    if (gl_LocalInvocationID.x == 0)  tile[lPos.y][0]  = imageLoad(mapRead, gPos + ivec2(-1, 0)).r;
    if (gl_LocalInvocationID.x == 15) tile[lPos.y][17] = imageLoad(mapRead, gPos + ivec2(1, 0)).r;
    if (gl_LocalInvocationID.y == 0)  tile[0][lPos.x]  = imageLoad(mapRead, gPos + ivec2(0, -1)).r;
    if (gl_LocalInvocationID.y == 15) tile[17][lPos.x] = imageLoad(mapRead, gPos + ivec2(0, 1)).r;

    // load corner halos
    if (gl_LocalInvocationID.x == 0  && gl_LocalInvocationID.y == 0)  tile[0][0]   = imageLoad(mapRead, gPos + ivec2(-1, -1)).r;
    if (gl_LocalInvocationID.x == 15 && gl_LocalInvocationID.y == 0)  tile[0][17]  = imageLoad(mapRead, gPos + ivec2(1, -1)).r;
    if (gl_LocalInvocationID.x == 0  && gl_LocalInvocationID.y == 15) tile[17][0]  = imageLoad(mapRead, gPos + ivec2(-1, 1)).r;
    if (gl_LocalInvocationID.x == 15 && gl_LocalInvocationID.y == 15) tile[17][17] = imageLoad(mapRead, gPos + ivec2(1, 1)).r;

    memoryBarrierShared();
    barrier();

    if (gPos.x >= map_width || gPos.y >= map_height) return;

    float sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += tile[lPos.y + dy][lPos.x + dx];
        }
    }
    
    float val = (sum / 9.0) * decay_rate;
    if (val < 0.01) val = 0.0;
    
    imageStore(mapWrite, gPos, vec4(val, 0.0, 0.0, 0.0));
}
'''

# compile compute shaders
agent_prog = ctx.compute_shader(agent_shader_source)
agent_prog['width'].value = WIDTH
agent_prog['height'].value = HEIGHT
agent_prog['map_width'].value = MAP_WIDTH
agent_prog['map_height'].value = MAP_HEIGHT
agent_prog['sensor_distance'].value = sensor_distance
agent_prog['sensor_angle'].value = sensor_angle
agent_prog['turn_speed'].value = turn_speed
agent_prog['speed'].value = speed
agent_prog['deposit_amount'].value = deposit_amount

blur_prog = ctx.compute_shader(blur_shader_source)
blur_prog['map_width'].value = MAP_WIDTH
blur_prog['map_height'].value = MAP_HEIGHT
blur_prog['decay_rate'].value = decay_rate

# rendering pipeline: vertex & fragment shaders
render_prog = ctx.program(
    vertex_shader='''
        #version 330
        in vec2 in_vert;
        out vec2 uv;
        void main() {
            uv = in_vert * 0.5 + 0.5;
            gl_Position = vec4(in_vert, 0.0, 1.0);
        }
    ''',
    fragment_shader='''
        #version 330
        uniform sampler2D tex;
        uniform vec3 colours[16]; // buffer for up to 16 colours
        uniform int num_colours;
        in vec2 uv;
        out vec4 f_color;
        
        void main() {
            float t = clamp(texture(tex, vec2(uv.x, 1.0 - uv.y)).r, 0.0, 1.0);
            
            // map the 0.0 -> 1.0 intensity across the number of segments
            float scaled_t = t * float(num_colours - 1);
            int idx = int(scaled_t);
            float f = fract(scaled_t);
            
            // prevent array out-of-bounds when intensity is exactly 1.0
            if (idx >= num_colours - 1) {
                idx = num_colours - 2;
                f = 1.0;
            }
            
            // blend the two relevant colours
            vec3 color = mix(colours[idx], colours[idx + 1], f);
            
            f_color = vec4(color / 255.0, 1.0);
        }
    '''
)

render_prog['num_colours'].value = len(colours)
# pad the array to match the glsl size (16 vec3s) using a list of tuples
padded_colours = []
for i in range(16):
    if i < len(colours):
        padded_colours.append(tuple(colours[i]))
    else:
        padded_colours.append((0, 0, 0)) # fill unused slots with black tuples

render_prog['colours'].value = tuple(padded_colours)

quad_buffer = ctx.buffer(np.array([-1.0, -1.0,  1.0, -1.0,  -1.0, 1.0,  1.0, 1.0], dtype='f4'))
vao = ctx.vertex_array(render_prog, [(quad_buffer, '2f', 'in_vert')])


def main():
    global trail_map, trail_map_next
    
    agent_groups = int(np.ceil(N / 1024))
    blur_group_x = int(np.ceil(MAP_WIDTH / 16))
    blur_group_y = int(np.ceil(MAP_HEIGHT / 16))
    
    frame_count = 0

    while 1:
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit(); exit()

        # gpu update agent pass
        agent_prog['frame'].value = frame_count
        frame_count += 1
        
        agent_buffer.bind_to_storage_buffer(0)
        agent_prog.run(group_x=agent_groups)

        # gpu blur and decay
        blur_prog.run(group_x=blur_group_x, group_y=blur_group_y)

        # swap bindings for the next frame
        trail_map, trail_map_next = trail_map_next, trail_map
        trail_map.bind_to_image(0, read=True, write=True)
        trail_map_next.bind_to_image(1, read=True, write=True)

        # gpu render pass
        ctx.clear(0.0, 0.0, 0.0)
        trail_map.use(location=0)
        render_prog['tex'].value = 0
        vao.render(moderngl.TRIANGLE_STRIP)

        pygame.display.flip()
        clock.tick(fps)

if __name__ == '__main__':
    main()