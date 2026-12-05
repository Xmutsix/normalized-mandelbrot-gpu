"""Optional FP64 path for built-in complex formulas on GPUs supporting fp64."""
import struct


def split_float(value):
    high = struct.unpack('f', struct.pack('f', value))[0]
    return high, value - high


FP64_FUNCTIONS = '''
uniform vec2 u_center_low;
uniform vec2 u_fixed_c_low;
dvec2 dcmul(dvec2 a, dvec2 b) {
    return dvec2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
dvec2 dnormalizeZ(dvec2 z, float strength) {
    if (u_normalization == 5) return z;
    double r = sqrt(dot(z, z));
    if (r < 1e-12) return z;
    double newR = r / (1.0 + r);
    double finalR = r + (newR - r) * double(strength);
    if (!u_allow_reflection) finalR = max(finalR, 0.0);
    return z / r * clamp(finalR, -1.0e6, 1.0e6);
}
'''

# The narrow supported subset is deliberate: arbitrary user graphs, geometric
# formulas and other normalization maps remain on the original float path.
FP64_BRANCH = '''
    if (u_formula < 8 && (u_plane == 0 || u_plane == 1) &&
        (u_normalization == 0 || u_normalization == 5) && u_initial != 2)
    {
        dvec2 dp = (dvec2(gl_FragCoord.xy) + dvec2(u_jitter)) / dvec2(u_resolution) * 2.0 - 1.0;
        dp.x *= double(u_resolution.x) / double(u_resolution.y);
        dp += dvec2(animOffset);
        dvec2 coord = dvec2(u_center) + dvec2(u_center_low) + dp * double(u_scale);
        dvec2 c = u_plane == 0 ? coord : dvec2(u_fixed_c) + dvec2(u_fixed_c_low);
        dvec2 z = u_plane == 1 ? coord : (u_initial == 1 ? c : dvec2(0.0));
        float sumRadius = 0.0, sumChange = 0.0, previousRadius = 0.0;
        float lastRadius = 0.0, angle = 0.0, escapeRadius = 4.0;
        int escapeIteration = 0;
        int iters = u_iterations;
        for (int i = 0; i < 2048; i++) {
            if (i >= iters) break;
            z = clamp(z, dvec2(-1.0e6), dvec2(1.0e6));
            dvec2 w = z;
            if (u_formula == 3 || u_formula == 5) w = abs(w);
            if (u_formula == 4) w.y = -w.y;
            if (u_formula == 6) w.x = abs(w.x);
            dvec2 power = dcmul(w, w);
            if (u_formula == 1) power = dcmul(power, w);
            if (u_formula == 2) power = dcmul(power, power);
            if (u_formula == 5) power = abs(power);
            if (u_formula == 7) power.x = abs(power.x);
            power = clamp(power, dvec2(-1.0e12), dvec2(1.0e12));
            dvec2 next = dnormalizeZ(power + c, u_strength);
            double dr = sqrt(dot(next, next));
            if (dr > 1.0e8 || dr != dr) { dr = 1.0e8; next = dvec2(1.0e8, 0.0); }
            float r = float(dr);
            if (escapeIteration == 0 && r > 4.0) { escapeIteration = i + 1; escapeRadius = r; }
            sumRadius += r;
            sumChange += abs(r - previousRadius);
            previousRadius = r;
            lastRadius = r;
            angle = atan(float(next.y), float(next.x));
            z = next;
        }
        // FP64_COLOUR_BODY
        return;
    }
'''


def fp64_shader(source):
    """Augment the standard shader while leaving its original fallback intact."""
    source = source.replace('#version 330 core', '#version 330 core\n#extension GL_ARB_gpu_shader_fp64 : require', 1)
    marker = 'void main()\n{\n    float aspect = u_resolution.x'
    if marker not in source: raise ValueError('Shader main marker missing')
    source = source.replace(marker, FP64_FUNCTIONS + '\n' + marker, 1)
    start = source.index('    float itersF = max(float(iters), 1.0);')
    end = source.index('    writeSample(paint(scalar, binaryValue));', start) + len('    writeSample(paint(scalar, binaryValue));')
    color = source[start:end]
    branch = FP64_BRANCH.replace('// FP64_COLOUR_BODY', color)
    marker = '    // Geometric fractals live in the image plane'
    if marker not in source: raise ValueError('Shader geometry marker missing')
    return source.replace(marker, branch + '\n' + marker, 1)


def supports_fp64(values):
    return (values['formula'] < 8 and values['plane'] in (0, 1)
            and values['normalization'] in (0, 5) and values['initial'] != 2)


def unsupported_times(timeline, baseline):
    """Check every interval boundary of discrete modes, including time zero."""
    times = {0.0}
    for name in ('formula', 'plane', 'normalization', 'initial'):
        times.update(key.time for key in timeline.tracks.get(name, []) if key.time < timeline.duration)
    return [t for t in sorted(times) if not supports_fp64(timeline.evaluate(t, baseline))]
