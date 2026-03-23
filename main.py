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

background = (0, 0, 15)
mid_colour = (10, 20, 180)
peak_colour = (0, 220, 255)

N = 5_000_000
speed = 1.5
turn_speed = 0.8
sensor_angle = np.pi / 4
sensor_distance = 10.0
decay_rate = 0.95

# gpu data set up
agents_data = np.zeros((N, 4), dtype=np.float32)
angles_init = np.random.uniform(0, np.pi * 2, N)
radii = np.random.uniform(0, min(HEIGHT, WIDTH) * 0.2, N)

agents_data[:, 0] = WIDTH / 2 + np.cos(angles_init) * radii  # x
agents_data[:, 1] = HEIGHT / 2 + np.sin(angles_init) * radii # y
agents_data[:, 2] = angles_init                              # angle
agents_data[:, 3] = np.random.randint(1, 1000000, N)         # random seed for GLSL

# send agent data to a gpu ssbo
agent_buffer = ctx.buffer(agents_data.tobytes())

trail_map = ctx.texture((WIDTH, HEIGHT), 1, dtype='f4')
trail_map_next = ctx.texture((WIDTH, HEIGHT), 1, dtype='f4')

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
    float seed;
};

layout(std430, binding = 0) buffer AgentBuffer {
    Agent agents[];
};

layout(r32f, binding = 0) uniform image2D trailMap;

uniform float sensor_distance;
uniform float sensor_angle;
uniform float turn_speed;
uniform float speed;
uniform int width;
uniform int height;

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
    ivec2 pos = ivec2(x + dir.x * sensor_distance, y + dir.y * sensor_distance);
    if (pos.x >= 0 && pos.x < width && pos.y >= 0 && pos.y < height) {
        return imageLoad(trailMap, pos).r;
    }
    return 0.0;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= agents.length()) return;

    Agent ag = agents[i];
    uint rng_state = uint(ag.seed);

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

    ag.seed = float(rng_state);
    agents[i] = ag;

    ivec2 p = ivec2(ag.x, ag.y);
    float val = imageLoad(trailMap, p).r;
    imageStore(trailMap, p, vec4(min(1.0, val + 0.1), 0.0, 0.0, 0.0));
}
'''

blur_shader_source = '''
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(r32f, binding = 0) uniform image2D mapRead;
layout(r32f, binding = 1) uniform image2D mapWrite;

uniform float decay_rate;
uniform int width;
uniform int height;

void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (pos.x >= width || pos.y >= height) return;

    float sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 p = pos + ivec2(dx, dy);
            if (p.x >= 0 && p.x < width && p.y >= 0 && p.y < height) {
                sum += imageLoad(mapRead, p).r;
            }
        }
    }
    float val = (sum / 9.0) * decay_rate;
    if (val < 0.01) val = 0.0;
    imageStore(mapWrite, pos, vec4(val, 0.0, 0.0, 0.0));
}
'''

# compile compute shaders
agent_prog = ctx.compute_shader(agent_shader_source)
agent_prog['width'].value = WIDTH
agent_prog['height'].value = HEIGHT
agent_prog['sensor_distance'].value = sensor_distance
agent_prog['sensor_angle'].value = sensor_angle
agent_prog['turn_speed'].value = turn_speed
agent_prog['speed'].value = speed

blur_prog = ctx.compute_shader(blur_shader_source)
blur_prog['width'].value = WIDTH
blur_prog['height'].value = HEIGHT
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
        uniform vec3 bg;
        uniform vec3 mid;
        uniform vec3 peak;
        in vec2 uv;
        out vec4 f_color;
        
        void main() {
            float t = texture(tex, vec2(uv.x, 1.0 - uv.y)).r;
            vec3 color;
            if (t < 0.5) {
                float f = min(t * 2.0, 1.0);
                color = mix(bg, mid, f);
            } else {
                float f = min((t - 0.5) * 2.0, 1.0);
                color = mix(mid, peak, f);
            }
            f_color = vec4(color / 255.0, 1.0);
        }
    '''
)

render_prog['bg'].value = tuple(background)
render_prog['mid'].value = tuple(mid_colour)
render_prog['peak'].value = tuple(peak_colour)

quad_buffer = ctx.buffer(np.array([-1.0, -1.0,  1.0, -1.0,  -1.0, 1.0,  1.0, 1.0], dtype='f4'))
vao = ctx.vertex_array(render_prog, [(quad_buffer, '2f', 'in_vert')])


def main():
    global trail_map, trail_map_next
    
    # calculate compute shader group sizes based on screen and agent counts
    agent_groups = int(np.ceil(N / 1024))
    blur_group_x = int(np.ceil(WIDTH / 16))
    blur_group_y = int(np.ceil(HEIGHT / 16))

    while 1:
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit(); exit()

        # gpu update agent pass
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