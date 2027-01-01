import sys
import os
import time
import math
import traceback
import logging
import copy

from dataclasses import dataclass

from node_graph import compile_glsl, make_preset
from fractal_scene import FractalScene, scene_glsl, scene_values, apply_scene_values, scene_supports_fp64
from graph_editor import GraphEditor
from timeline_ui import TimelinePanel
from deep_precision import fp64_shader, split_float

from PySide6.QtCore import Qt, QTimer, QPoint
from PySide6.QtGui import QSurfaceFormat, QColor
from PySide6.QtOpenGL import (
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QSlider,
    QComboBox,
    QDoubleSpinBox,
    QCheckBox,
    QPushButton,
    QGroupBox,
    QSplitter,
    QScrollArea,
    QTextEdit,
    QMessageBox,
    QColorDialog,
)


# ============================================================
# PATHS / DEBUG
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "netbrot_debug.log")

logging.basicConfig(
    filename=LOG_FILE,
    filemode="w",
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

DEBUG_PANEL = None


def log(message, level=logging.INFO):
    message = str(message)

    if level == logging.ERROR:
        logging.error(message)
    elif level == logging.WARNING:
        logging.warning(message)
    elif level == logging.DEBUG:
        logging.debug(message)
    else:
        logging.info(message)

    print(message, flush=True)

    try:
        if DEBUG_PANEL is not None:
            DEBUG_PANEL.add_message(message, level)
    except Exception:
        pass


def exception_hook(exc_type, exc_value, exc_tb):
    text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))

    log("UNHANDLED PYTHON EXCEPTION:\n" + text, logging.ERROR)

    try:
        if DEBUG_PANEL is not None:
            DEBUG_PANEL.set_status("PYTHON ERROR")
            DEBUG_PANEL.add_message(text, logging.ERROR)
    except Exception:
        pass


sys.excepthook = exception_hook


# ============================================================
# SHADERS
# ============================================================

VERTEX_SHADER = """
#version 330 core

out vec2 v_uv;

void main()
{
    vec2 p;

    if (gl_VertexID == 0)
        p = vec2(-1.0, -1.0);
    else if (gl_VertexID == 1)
        p = vec2(3.0, -1.0);
    else
        p = vec2(-1.0, 3.0);

    v_uv = p * 0.5 + 0.5;

    gl_Position = vec4(p, 0.0, 1.0);
}
"""


# ------------------------------------------------------------
# u_strength теперь может принимать значения вплоть до ±1000.
#
# При больших |strength| рост/сжатие радиуса может быть
# экстремально резким на каждой итерации, поэтому защита от
# переполнения (clamp на r и на finalR) усилена.
# ------------------------------------------------------------

FRAGMENT_SHADER = """
#version 330 core

in vec2 v_uv;

out vec4 fragColor;

uniform vec2 u_resolution;
uniform vec2 u_center;

uniform float u_scale;       // = 3.5 / zoom

uniform int u_iterations;

uniform int u_normalization; // 0=rational 1=tanh 2=exp 3=power 4=clamp 5=none
uniform float u_strength;    // -1000.0 .. 1000.0

uniform bool u_allow_reflection;

uniform int u_initial;       // 0=zero 1=c 2=random

uniform int u_color_mode;    // 0=average 1=final 2=activity 3=angle

uniform float u_time;
uniform bool u_animate;
uniform int u_formula;
uniform int u_plane;
uniform vec2 u_fixed_c;
uniform vec2 u_fixed_z;
uniform float u_geometry_ratio;
uniform float u_geometry_rotation;
uniform vec2 u_jitter;
uniform sampler2D u_history;
uniform int u_sample_count;
uniform int u_palette;
uniform vec3 u_color_low;
uniform vec3 u_color_high;
uniform float u_threshold;


vec2 cmul(vec2 a, vec2 b)
{
    return vec2(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x
    );
}


// 64-term Euler-accelerated eta series; not the Borwein algorithm.
const float zetaWeights[64] = float[64](
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    0.999999999995,
    0.999999999962,
    0.999999999722,
    0.999999998229,
    0.999999990018,
    0.999999949707,
    0.999999771669,
    0.999999059519,
    0.999996465256,
    0.999987817714,
    0.999961334616,
    0.999886558809,
    0.999691310868,
    0.999218605328,
    0.998155017862,
    0.995926548886,
    0.991570904978,
    0.983617120451,
    0.970029405217,
    0.948289060842,
    0.91567854428,
    0.869782261712,
    0.809133602603,
    0.733845611986,
    0.646009622933,
    0.549673376874,
    0.450326623126,
    0.353990377067,
    0.266154388014,
    0.190866397397,
    0.130217738288,
    0.0843214557199,
    0.051710939158,
    0.0299705947835,
    0.0163828795494,
    0.00842909502214,
    0.00407345111435,
    0.00184498213827,
    0.000781394672414,
    0.000308689132034,
    0.000113441191442,
    3.86653844064e-05,
    1.21822860815e-05,
    3.53474377127e-06,
    9.40481078215e-07,
    2.28330535022e-07,
    5.02928992242e-08,
    9.98249111893e-09,
    1.77111169009e-09,
    2.78133612116e-10,
    3.81907067277e-11,
    4.51450948022e-12,
    4.50140846906e-13,
    3.6815223179e-14,
    2.37142120177e-15,
    1.12811236047e-16,
    3.52365706058e-18,
    5.42101086243e-20
);
vec2 complexExp(vec2 z) { return exp(z.x) * vec2(cos(z.y), sin(z.y)); }
vec2 zetaCdiv(vec2 a, vec2 b) { return cmul(a,vec2(b.x,-b.y))/dot(b,b); }
vec2 zetaClog(vec2 z) { return vec2(log(length(z)),atan(z.y,z.x)); }
vec2 zetaLogGamma(vec2 z) {
    vec2 q=z-vec2(1.0,0.0);
    vec2 a=vec2(0.99999999999980993,0.0);
    a+=zetaCdiv(vec2(676.5203681218851,0.0),q+vec2(1,0));
    a+=zetaCdiv(vec2(-1259.1392167224028,0.0),q+vec2(2,0));
    a+=zetaCdiv(vec2(771.32342877765313,0.0),q+vec2(3,0));
    a+=zetaCdiv(vec2(-176.61502916214059,0.0),q+vec2(4,0));
    a+=zetaCdiv(vec2(12.507343278686905,0.0),q+vec2(5,0));
    a+=zetaCdiv(vec2(-0.13857109526572012,0.0),q+vec2(6,0));
    a+=zetaCdiv(vec2(9.984369578019572e-6,0.0),q+vec2(7,0));
    a+=zetaCdiv(vec2(1.5056327351493116e-7,0.0),q+vec2(8,0));
    vec2 t=q+vec2(7.5,0.0);
    return vec2(0.9189385332,0)+cmul(q+vec2(0.5,0.0),zetaClog(t))-t+zetaClog(a);
}
vec2 zetaLogSin(vec2 w) {
    if (w.y>=0.0)
        return vec2(w.y-log(2.0),1.57079632679-w.x)+zetaClog(vec2(1,0)-complexExp(vec2(-2.0*w.y,2.0*w.x)));
    return vec2(-w.y-log(2.0),w.x-1.57079632679)+zetaClog(vec2(1,0)-complexExp(vec2(2.0*w.y,-2.0*w.x)));
}
bool zetaApprox(vec2 s, out vec2 result) {
    if (s.x>30.0) { result=vec2(1.0,0.0); return true; }
    if (abs(s.y)>45.0 || length(s-vec2(1,0))<1e-5) return false;
    bool reflect=s.x<0.5 && length(s)>=0.05;
    vec2 q=reflect ? vec2(1.0,0.0)-s : s;
    float k=floor(q.y*log(2.0)/6.28318530718+0.5);
    vec2 root=vec2(1.0,k*6.28318530718/log(2.0));
    vec2 delta=q-root;
    bool removable=abs(k)>0.5 && length(delta)<0.002;
    vec2 eta=vec2(0), d1=vec2(0), d2=vec2(0), d3=vec2(0);
    for (int j=0; j<64; ++j) {
        float t=log(float(j+1));
        vec2 term=(j % 2 == 0 ? zetaWeights[j] : -zetaWeights[j])*complexExp(-(removable ? root : q)*t);
        if (removable) { d1-=term*t; d2+=term*t*t; d3-=term*t*t*t; }
        else eta+=term;
    }
    if (removable) {
        vec2 num=d1+cmul(d2,delta)*0.5+cmul(d3,cmul(delta,delta))/6.0;
        vec2 den=vec2(log(2.0),0)-delta*(log(2.0)*log(2.0)*0.5)+cmul(delta,delta)*(log(2.0)*log(2.0)*log(2.0)/6.0);
        result=zetaCdiv(num,den);
    } else {
        vec2 den=vec2(1.0,0.0)-complexExp((vec2(1.0,0.0)-q)*log(2.0));
        if (dot(den,den)<1e-12) return false;
        result=zetaCdiv(eta,den);
    }
    if (reflect) {
        vec2 w=1.57079632679*s;
        vec2 logfactor=s*log(2.0)+(s-vec2(1,0))*log(3.14159265359)+zetaLogSin(w)+zetaLogGamma(vec2(1,0)-s);
        if (logfactor.x>80.0) return false;
        result=cmul(complexExp(logfactor),result);
    }
    return !any(isnan(result)) && !any(isinf(result));
}
vec3 toLinear(vec3 c);
void writeSample(vec3 color);
void renderZetaNewton(vec2 point) {
    vec2 orbit=point;
    const float roots[7] = float[7](14.1347251417347,21.0220396387716,25.0108575801457,
                                   30.4248761258595,32.9350615877392,37.5861781588257,40.9187190121475);
    const vec3 colors[7] = vec3[7](vec3(.97,.58,.58),vec3(.81,.34,.62),vec3(.62,.27,.80),
        vec3(.93,.55,.73),vec3(.72,.42,.80),vec3(.92,.59,.50),vec3(.63,.34,.71));
    vec3 background=toLinear(vec3(.035,.06,.29));
    for (int i=0; i<2048; ++i) {
        if (i>=u_iterations) break;
        vec2 f;
        if (!zetaApprox(orbit,f)) { writeSample(vec3(0.0,1.0,0.0)); return; }
        if (length(f)<.001) {
            int best=0; float delta=abs(orbit.y-roots[0]);
            for (int r=1; r<7; ++r) if (abs(orbit.y-roots[r])<delta) {best=r; delta=abs(orbit.y-roots[r]);}
            if (abs(orbit.x-.5)<.02 && delta<.02) {
                float brightness=.35+.65*exp(-float(i)/18.0);
                vec3 col=colors[best]*brightness;
                if (u_palette==1) col=vec3(1.0);
                else if (u_palette==2) col=vec3(dot(col,vec3(.2126,.7152,.0722)));
                writeSample(toLinear(col)); return;
            }
            break;
        }
        vec2 fp,fm;
        const float h=.003;
        if (!zetaApprox(orbit+vec2(h,0),fp) || !zetaApprox(orbit-vec2(h,0),fm)) break;
        vec2 derivative=(fp-fm)/(2.0*h);
        if (dot(derivative,derivative)<1e-10) break;
        orbit-=zetaCdiv(f,derivative);
        if (any(isnan(orbit)) || any(isinf(orbit))) { writeSample(vec3(0.0,1.0,0.0)); return; }
        if (abs(orbit.x)>30.0 || abs(orbit.y)>40.0) break;
    }
    writeSample(background);
}

vec2 customOrbit(vec2 z, vec2 c)
{
    // CUSTOM_GRAPH_BODY
}

float hash(vec2 p)
{
    return fract(
        sin(
            dot(p, vec2(127.1, 311.7))
        ) * 43758.5453123
    );
}


vec2 normalizeZ(vec2 z, float strength)
{
    if (u_normalization == 5)
        return z; // none

    float r = length(z);

    if (r < 1e-12)
        return z;

    float newR;

    if (u_normalization == 0)
    {
        newR = r / (1.0 + r);
    }
    else if (u_normalization == 1)
    {
        newR = tanh(r);
    }
    else if (u_normalization == 2)
    {
        newR = 1.0 - exp(-r);
    }
    else if (u_normalization == 3)
    {
        newR = r / sqrt(1.0 + r * r);
    }
    else
    {
        newR = min(r, 1.0);
    }

    // mix(r, newR, t) = r + (newR - r) * t
    //
    // При больших |t| (до 1000) это слагаемое может быть
    // огромным, поэтому ограничиваем итоговый finalR разумным
    // потолком, чтобы избежать Inf/NaN на следующих шагах.

    float finalR = mix(r, newR, strength);

    if (!u_allow_reflection)
    {
        finalR = max(finalR, 0.0);
    }

    finalR = clamp(finalR, -1.0e6, 1.0e6);

    return z / r * finalR;
}


vec3 hsv2rgb(float h, float s, float v)
{
    h = fract(h);

    vec3 k = vec3(1.0, 2.0 / 3.0, 1.0 / 3.0);

    vec3 p = abs(fract(h + k) * 6.0 - 3.0);

    vec3 rgb = mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), s);

    return v * rgb;
}


// Palette colors are supplied in sRGB, converted to linear before averaging.
vec3 toLinear(vec3 c)
{
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)),
               step(vec3(0.04045), c));
}

vec3 paint(float value, bool binaryValue)
{
    value = clamp(value, 0.0, 1.0);
    if (u_palette == 1) return vec3(binaryValue ? 1.0 : 0.0);
    if (u_palette == 2) return vec3(value);
    return mix(toLinear(u_color_low), toLinear(u_color_high), value);
}

void writeSample(vec3 color)
{
    if (u_sample_count == 0) fragColor = vec4(color, 1.0);
    else
    {
        vec3 previous = texelFetch(u_history, ivec2(gl_FragCoord.xy), 0).rgb;
        fragColor = vec4(previous + (color - previous) / float(u_sample_count + 1), 1.0);
    }
}

void main()
{
    float aspect = u_resolution.x / max(u_resolution.y, 1.0);

    vec2 p = (v_uv + u_jitter / u_resolution) * 2.0 - 1.0;
    p.x *= aspect;

    vec2 animOffset = vec2(0.0);

    if (u_animate)
    {
        animOffset =
            0.01 * vec2(
                sin(u_time * 0.31),
                cos(u_time * 0.27)
            );
    }

    vec2 point = u_center + (p + animOffset) * u_scale;

    // Geometric fractals live in the image plane, not in a complex
    // parameter plane. Iterate inverse affine maps in a fixed domain.
    if (u_formula >= 8 && u_formula <= 11)
    {
        float cs = cos(u_geometry_rotation);
        float sn = sin(u_geometry_rotation);
        point = vec2(cs * point.x + sn * point.y,
                     -sn * point.x + cs * point.y);
        bool inside = true;
        int levels = min(u_iterations, 16);
        if (u_formula == 8) // Sierpinski triangle: barycentric coordinates
        {
            vec2 q = vec2((point.x + 1.0) * 0.5 - (point.y + 1.0) * 0.25,
                          (point.y + 1.0) * 0.5);
            inside = q.x >= 0.0 && q.y >= 0.0 && q.x + q.y <= 1.0;
            for (int i = 0; i < 16; i++)
            {
                if (!inside || i >= levels) break;
                float third = 1.0 - q.x - q.y;
                float ratio = u_geometry_ratio;
                float threshold = 1.0 - 1.0 / ratio;
                if (q.x >= threshold) q = vec2(ratio * q.x - (ratio - 1.0), ratio * q.y);
                else if (q.y >= threshold) q = vec2(ratio * q.x, ratio * q.y - (ratio - 1.0));
                else if (third >= threshold) q *= ratio;
                else inside = false;
            }
        }
        else // Square-based fractals in [-1, 1]²
        {
            vec2 q = (point + 1.0) * 0.5;
            inside = all(greaterThanEqual(q, vec2(0.0))) &&
                     all(lessThanEqual(q, vec2(1.0)));
            for (int i = 0; i < 16; i++)
            {
                if (!inside || i >= levels) break;
                float ratio = u_geometry_ratio;
                // Three possible copies per axis, including the middle one.
                // For ratio > 3, the gaps between copies grow symmetrically.
                vec2 scaled = q * ratio;
                vec2 cell = clamp(floor(scaled * 2.0 / (ratio - 1.0)), 0.0, 2.0);
                vec2 local = scaled - cell * (ratio - 1.0) * 0.5;
                if (any(lessThan(local, vec2(0.0))) || any(greaterThan(local, vec2(1.0))))
                    inside = false;
                bool middleX = cell.x == 1.0;
                bool middleY = cell.y == 1.0;
                if (u_formula == 9 && middleX && middleY) inside = false;
                if (u_formula == 10 && (middleX || middleY)) inside = false;
                if (u_formula == 11 && (middleX != middleY)) inside = false;
                q = local;
            }
        }
        writeSample(paint(inside ? 1.0 : 0.0, inside));
        return;
    }

    if (u_formula == 13) { renderZetaNewton(point); return; }
    vec2 c = u_fixed_c;
    float strength = u_strength;
    if (u_plane == 0) c = point;
    if (u_plane == 2) { c.x = point.x; strength = point.y; }
    if (u_plane == 3) { c.y = point.x; strength = point.y; }
    if (u_plane == 4) c.x = point.y;
    if (u_plane == 5) c.y = point.y;

    vec2 z;

    if (u_initial == 0)
    {
        z = vec2(0.0);
    }
    else if (u_initial == 1)
    {
        z = c;
    }
    else
    {
        float rx = hash(gl_FragCoord.xy) * 2.0 - 1.0;
        float ry = hash(gl_FragCoord.xy + vec2(37.0, 17.0)) * 2.0 - 1.0;

        z = vec2(rx, ry);
    }

    // Dynamical and mixed planes explicitly specify z0, overriding the
    // initial-value selector used by parameter planes.
    if (u_plane == 1) z = point;
    if (u_plane == 4) z = vec2(point.x, u_fixed_z.y);
    if (u_plane == 5) z = vec2(u_fixed_z.x, point.x);

    float sumRadius = 0.0;
    float sumChange = 0.0;
    float previousRadius = 0.0;
    float lastRadius = 0.0;
    float angle = 0.0;

    int iters = u_iterations;
    int escapeIteration = 0;
    float escapeRadius = 4.0;

    for (int i = 0; i < 2048; i++)
    {
        if (i >= iters)
            break;

        // Bound input before polynomial evaluation to prevent overflow.
        z = clamp(z, vec2(-1.0e6), vec2(1.0e6));
        vec2 w = z;
        if (u_formula == 3 || u_formula == 5) w = abs(w);
        if (u_formula == 4) w.y = -w.y;
        if (u_formula == 6) w = vec2(abs(w.x), w.y);
        vec2 power = cmul(w, w);
        if (u_formula == 1) power = cmul(power, w);
        if (u_formula == 2) power = cmul(power, power);
        if (u_formula == 5) power = abs(power);
        if (u_formula == 7) power.x = abs(power.x);
        // Keep the normalization calculation finite even for z^4.
        power = clamp(power, vec2(-1.0e12), vec2(1.0e12));
        vec2 rawNext = u_formula == 12 ? customOrbit(z, c) : power + c;
        vec2 next = normalizeZ(rawNext, strength);

        float r = length(next);

        if (r > 1.0e8 || r != r) // r != r ловит NaN
        {
            r = 1.0e8;
            next = vec2(1.0e8, 0.0);
        }

        if (escapeIteration == 0 && r > 4.0)
        {
            escapeIteration = i + 1;
            escapeRadius = r;
        }

        sumRadius += r;

        sumChange += abs(r - previousRadius);

        previousRadius = r;
        lastRadius = r;

        angle = atan(next.y, next.x);

        z = next;
    }

    float itersF = max(float(iters), 1.0);

    float average = sumRadius / itersF;
    float activity = sumChange / itersF;

    float scalar;
    if (u_color_mode == 0) scalar = 1.0 - exp(-average);
    else if (u_color_mode == 1) scalar = 1.0 - exp(-lastRadius);
    else if (u_color_mode == 2) scalar = 1.0 - exp(-activity * 2.0);
    else if (u_color_mode == 3) scalar = (angle + 3.14159265) / 6.2831853;
    else
    {
        // Continuous escape-time estimate; for normalized orbits it is an
        // artistic interpolation, not a proof of mathematical membership.
        float power = u_formula == 1 ? 3.0 : (u_formula == 2 ? 4.0 : 2.0);
        float smoothEscape = float(escapeIteration) + 1.0 -
            log(max(log(max(escapeRadius, 4.0)) / log(4.0), 1e-6)) / log(power);
        scalar = escapeIteration == 0 ? 0.0 : 1.0 - exp(-max(smoothEscape, 0.0) * 0.08);
    }
    bool binaryValue = u_color_mode == 4 ? escapeIteration == 0 : scalar >= u_threshold;
    writeSample(paint(scalar, binaryValue));
}
"""


DISPLAY_SHADER = """
#version 330 core
out vec4 fragColor;
uniform sampler2D u_image;
uniform bool u_binary;
uniform bool u_hdr;
uniform float u_hdr_peak;

// ST 2084 (PQ): linear RGB is converted to absolute luminance in nits.
vec3 pqEncode(vec3 luminance) {
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    vec3 p = pow(clamp(luminance / 10000.0, 0.0, 1.0), vec3(m1));
    return pow((c1 + c2 * p) / (1.0 + c3 * p), vec3(m2));
}

void main()
{
    vec3 linearColor = clamp(texelFetch(u_image, ivec2(gl_FragCoord.xy), 0).rgb, 0.0, 1.0);
    if (u_binary) {
        float b = linearColor.r >= 0.5 ? 1.0 : 0.0;
        linearColor = vec3(b);
    }
    if (u_hdr) {
        // Linear sRGB/Rec.709 primaries -> linear Rec.2020 (D65).
        vec3 bt2020 = vec3(
            dot(linearColor, vec3(0.627404, 0.329283, 0.043313)),
            dot(linearColor, vec3(0.069097, 0.919540, 0.011362)),
            dot(linearColor, vec3(0.016391, 0.088013, 0.895595)));
        fragColor = vec4(pqEncode(max(bt2020, 0.0) * u_hdr_peak), 1.0);
    } else {
        vec3 srgb = mix(12.92 * linearColor,
                        1.055 * pow(linearColor, vec3(1.0 / 2.4)) - 0.055,
                        step(vec3(0.0031308), linearColor));
        fragColor = vec4(srgb, 1.0);
    }
}
"""


def halton(index, base):
    result, factor = 0.0, 1.0
    while index:
        factor /= base
        result += factor * (index % base)
        index //= base
    return result


def sample_offset(index):
    # Centered first sample gives immediate usable feedback when interacting.
    return (0.0, 0.0) if index == 0 else (halton(index, 2) - 0.5, halton(index, 3) - 0.5)


# ============================================================
# STATE
# ============================================================

@dataclass
class FractalState:
    center_x: float = -0.5
    center_y: float = 0.0

    zoom: float = 1.0

    iterations: int = 100

    # 0=rational 1=tanh 2=exp 3=power 4=clamp 5=none
    normalization: int = 0

    # Теперь -1000.0 .. 1000.0, точность до 6 знаков.
    strength: float = 1.0

    allow_reflection: bool = True

    # 0=zero 1=c 2=random
    initial: int = 0

    # 0=average 1=final 2=activity 3=angle
    color_mode: int = 0

    animate: bool = False
    formula: int = 0
    plane: int = 0
    fixed_c_x: float = -0.8
    fixed_c_y: float = 0.156
    fixed_z_x: float = 0.0
    fixed_z_y: float = 0.0
    geometry_ratio: float = 2.0
    geometry_rotation: float = 0.0
    samples: int = 32
    palette: int = 0
    color_low: tuple = (0.025, 0.035, 0.08)
    color_high: tuple = (0.92, 0.68, 0.36)
    threshold: float = 0.5
    custom_revision: int = 0
    high_precision: bool = False


# ============================================================
# DEBUG PANEL
# ============================================================

class DebugPanel(QWidget):

    def __init__(self):
        super().__init__()

        layout = QVBoxLayout(self)

        top = QHBoxLayout()

        title = QLabel("NETBROT MINI DEBUGGER")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")

        top.addWidget(title)
        top.addStretch()

        clear_button = QPushButton("Очистить")
        clear_button.clicked.connect(self.clear)
        top.addWidget(clear_button)

        layout.addLayout(top)

        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setStyleSheet(
            """
            QTextEdit {
                background-color: #080a0d;
                color: #d8dde6;
                border: 1px solid #30353d;
                font-family: Consolas;
                font-size: 9pt;
            }
            """
        )

        layout.addWidget(self.console)

        self.status = QLabel("Статус: запуск...")
        self.status.setStyleSheet("font-weight: bold;")

        layout.addWidget(self.status)

    def add_message(self, message, level=logging.INFO):
        if level == logging.ERROR:
            prefix = "ERROR"
        elif level == logging.WARNING:
            prefix = "WARN"
        elif level == logging.DEBUG:
            prefix = "DEBUG"
        else:
            prefix = "INFO"

        timestamp = time.strftime("%H:%M:%S")

        self.console.append(f"[{timestamp}] [{prefix}] {message}")

        bar = self.console.verticalScrollBar()
        bar.setValue(bar.maximum())

    def set_status(self, text):
        self.status.setText("Статус: " + str(text))

    def clear(self):
        self.console.clear()


# ============================================================
# OPENGL FRACTAL
# ============================================================

class MandelbrotWidget(QOpenGLWidget):

    def __init__(self, state, debug_panel, is_preview=False):
        super().__init__()

        self.state = state
        self.debug_panel = debug_panel
        self.is_preview = is_preview
        self.custom_graph = make_preset('mandelbrot')
        self.scene = FractalScene()
        self.scene_revision = 0
        self.scene_panel = None

        self.program = None
        self.vao = None
        self.display_program = None
        self.history = []
        self.history_size = None
        self.sample_count = 0
        self.history_key = None
        self.export_size = None
        self.export_in_progress = False
        self.export_framebuffer = None
        self.export_samples = 1
        self.export_tile = None
        self.export_tile_last = True
        self.export_sync_gpu = False
        self.export_hdr = False
        self.export_hdr_peak = 1000.0
        self.opengl_ready = False
        self.failed = False

        self.loc_resolution = -1
        self.loc_center = -1
        self.loc_scale = -1
        self.loc_iterations = -1
        self.loc_normalization = -1
        self.loc_strength = -1
        self.loc_allow_reflection = -1
        self.loc_initial = -1
        self.loc_color_mode = -1
        self.loc_time = -1
        self.loc_animate = -1
        self.loc_formula = -1
        self.loc_plane = -1
        self.loc_fixed_c = -1
        self.loc_fixed_z = -1
        self.loc_geometry_ratio = -1
        self.loc_geometry_rotation = -1

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

        self.elapsed = 0.0

        self.dragging = False
        self.last_mouse = QPoint()

        self.frame_counter = 0
        self.last_fps_time = time.monotonic()
        self.fps = 0.0

        self.setMinimumSize(640, 480)
        self.setFocusPolicy(Qt.StrongFocus)

        log("MandelbrotWidget создан.")

    # --------------------------------------------------------
    # TIMER
    # --------------------------------------------------------

    def tick(self):
        if self.export_in_progress:
            return
        self.elapsed += 0.016
        now = time.monotonic()

        if now - self.last_fps_time >= 1.0:
            elapsed = now - self.last_fps_time
            self.fps = self.frame_counter / max(elapsed, 0.0001)

            self.frame_counter = 0
            self.last_fps_time = now

            if not self.is_preview:
                try:
                    self.window().setWindowTitle(
                        f"NetBrot | {self.fps:.0f} FPS | выборок: {self.sample_count}/{1 if self.state.animate else self.state.samples}"
                    )
                except Exception:
                    pass

        if not self.export_in_progress and (self.state.animate or self.sample_count < self.state.samples):
            self.update()

    # --------------------------------------------------------
    # OPENGL INIT
    # --------------------------------------------------------

    def initializeGL(self):
        log("initializeGL() started.")

        try:
            context = self.context()

            if context is None:
                raise RuntimeError("OpenGL context == None")

            fmt = context.format()

            log("OpenGL context получен.")
            log(f"OpenGL version: {fmt.majorVersion()}.{fmt.minorVersion()}")
            log(f"OpenGL profile: {fmt.profile()}")

            functions = context.functions()

            vendor = functions.glGetString(0x1F00)
            renderer = functions.glGetString(0x1F01)
            version = functions.glGetString(0x1F02)

            def decode(value):
                if value is None:
                    return "<NULL>"
                if isinstance(value, bytes):
                    return value.decode("utf-8", errors="replace")
                return str(value)

            vendor = decode(vendor)
            renderer = decode(renderer)
            version = decode(version)

            log("GPU Vendor: " + vendor)
            log("GPU Renderer: " + renderer)
            log("OpenGL Version: " + version)

            self.debug_panel.set_status("GPU: " + renderer)

            log("Создаём QOpenGLShaderProgram...")
            self.program = QOpenGLShaderProgram(self)

            log("Компиляция vertex shader...")
            vertex_ok = self.program.addShaderFromSourceCode(
                QOpenGLShader.Vertex, VERTEX_SHADER
            )

            if not vertex_ok:
                shader_log = self.program.log()
                log("VERTEX SHADER ERROR:\n" + shader_log, logging.ERROR)
                self.debug_panel.set_status("Ошибка vertex shader")
                return

            log("Vertex shader OK.")

            log("Компиляция fragment shader...")
            fragment_ok = self.program.addShaderFromSourceCode(
                QOpenGLShader.Fragment, self.custom_shader_source(self.custom_graph, self.state.high_precision)
            )

            if not fragment_ok:
                shader_log = self.program.log()
                log("FRAGMENT SHADER ERROR:\n" + shader_log, logging.ERROR)
                self.debug_panel.set_status("Ошибка fragment shader")
                return

            log("Fragment shader OK.")

            log("Линкуем shader program...")
            link_ok = self.program.link()

            if not link_ok:
                shader_log = self.program.log()
                log("SHADER LINK ERROR:\n" + shader_log, logging.ERROR)
                self.debug_panel.set_status("Ошибка shader link")
                return

            log("Shader program LINK OK.")
            self.display_program = QOpenGLShaderProgram(self)
            if not self.display_program.addShaderFromSourceCode(QOpenGLShader.Vertex, VERTEX_SHADER):
                raise RuntimeError(self.display_program.log())
            if not self.display_program.addShaderFromSourceCode(QOpenGLShader.Fragment, DISPLAY_SHADER):
                raise RuntimeError(self.display_program.log())
            if not self.display_program.link():
                raise RuntimeError(self.display_program.log())

            functions.glClearColor(0.01, 0.01, 0.015, 1.0)

            log("Создаём VAO...")

            self.vao = QOpenGLVertexArrayObject(self)

            if not self.vao.create():
                raise RuntimeError("Не удалось создать VAO.")

            log("VAO создан.")

            self.refresh_uniform_locations()

            log(
                "Uniform locations: "
                f"resolution={self.loc_resolution}, "
                f"center={self.loc_center}, "
                f"scale={self.loc_scale}, "
                f"iterations={self.loc_iterations}, "
                f"normalization={self.loc_normalization}, "
                f"strength={self.loc_strength}, "
                f"allow_reflection={self.loc_allow_reflection}, "
                f"initial={self.loc_initial}, "
                f"color_mode={self.loc_color_mode}, "
                f"time={self.loc_time}, "
                f"animate={self.loc_animate}"
            )

            self.opengl_ready = True
            self.failed = False

            self.debug_panel.set_status("GPU renderer готов")
            log("initializeGL() SUCCESS.")

        except Exception:
            text = traceback.format_exc()
            log("initializeGL() EXCEPTION:\n" + text, logging.ERROR)
            self.failed = True
            self.debug_panel.set_status("ОШИБКА initializeGL")

    def custom_shader_source(self, graph, high_precision=False):
        source = FRAGMENT_SHADER.replace('// CUSTOM_GRAPH_BODY', compile_glsl(graph))
        source = source.replace('void main()\n{\n    float aspect', scene_glsl(self.scene, high_precision) + '\nvoid main()\n{\n    float aspect')
        scene_branch = '    if (u_scene_enabled) { renderScene(point); return; }\n\n'
        if high_precision:
            scene_branch = '''    if (u_scene_enabled) {
        if (u_scene_fp64_eligible) {
            dvec2 dp=(dvec2(gl_FragCoord.xy)+dvec2(u_jitter))/dvec2(u_resolution)*2.0-1.0;
            dp.x*=double(u_resolution.x)/double(u_resolution.y);
            dp+=dvec2(animOffset);
            renderScene64(dvec2(u_center)+dvec2(u_center_low)+dp*double(u_scale));
        } else renderScene(point);
        return;
    }

'''
        source = source.replace('    // Geometric fractals live', scene_branch + '    // Geometric fractals live')
        return fp64_shader(source) if high_precision else source

    def update_scene_program(self):
        if not self.opengl_ready:
            return
        self.makeCurrent()
        try:
            candidate = self.build_fractal_program(self.custom_graph, self.state.high_precision)
            old = self.program
            self.program = candidate
            self.refresh_uniform_locations()
            old.removeAllShaders(); old.deleteLater()
        finally:
            self.doneCurrent()
        self.scene_changed()

    def scene_changed(self):
        if getattr(self, 'precision_callback', None): self.precision_callback()
        if getattr(self, 'scene_controls_callback', None): self.scene_controls_callback()
        self.scene_revision += 1
        self.history_key = None
        self.update()

    def set_scene_uniforms(self, functions):
        scene = self.scene
        loc = self.program.uniformLocation
        functions.glUniform1i(loc('u_scene_enabled'), int(scene.enabled))
        functions.glUniform1i(loc('u_scene_local'), int(scene.local))
        functions.glUniform1f(loc('u_scene_coupling'), scene.coupling)
        functions.glUniform1i(loc('u_scene_count'), len(scene.objects))
        eligible = scene_supports_fp64(scene, self.state.normalization)
        functions.glUniform1i(loc('u_scene_fp64_eligible'), int(eligible))
        for i, obj in enumerate(scene.objects):
            def name(n): return f'u_scene_{n}[{i}]'
            functions.glUniform1i(loc(name('formula')), obj.formula)
            functions.glUniform1i(loc(name('iterations')), obj.iterations)
            functions.glUniform1i(loc(name('visible')), int(obj.enabled))
            functions.glUniform2f(loc(name('pos')), obj.x, obj.y)
            functions.glUniform2f(loc(name('c')), obj.c_x, obj.c_y)
            if self.state.high_precision:
                functions.glUniform2f(loc(name('pos_low')), split_float(obj.x)[1], split_float(obj.y)[1])
                functions.glUniform2f(loc(name('c_low')), split_float(obj.c_x)[1], split_float(obj.c_y)[1])
            functions.glUniform1f(loc(name('scale')), obj.scale)
            functions.glUniform1f(loc(name('radius')), obj.radius)
            functions.glUniform1f(loc(name('softness')), obj.softness)

    def refresh_uniform_locations(self):
        self.loc_resolution = self.program.uniformLocation("u_resolution")
        self.loc_center = self.program.uniformLocation("u_center")
        self.loc_scale = self.program.uniformLocation("u_scale")
        self.loc_iterations = self.program.uniformLocation("u_iterations")
        self.loc_normalization = self.program.uniformLocation("u_normalization")
        self.loc_strength = self.program.uniformLocation("u_strength")
        self.loc_allow_reflection = self.program.uniformLocation(
            "u_allow_reflection"
        )
        self.loc_initial = self.program.uniformLocation("u_initial")
        self.loc_color_mode = self.program.uniformLocation("u_color_mode")
        self.loc_time = self.program.uniformLocation("u_time")
        self.loc_animate = self.program.uniformLocation("u_animate")
        self.loc_formula = self.program.uniformLocation("u_formula")
        self.loc_plane = self.program.uniformLocation("u_plane")
        self.loc_fixed_c = self.program.uniformLocation("u_fixed_c")
        self.loc_fixed_z = self.program.uniformLocation("u_fixed_z")
        self.loc_geometry_ratio = self.program.uniformLocation("u_geometry_ratio")
        self.loc_geometry_rotation = self.program.uniformLocation("u_geometry_rotation")

    def build_fractal_program(self, graph, high_precision):
        """Compile a replacement while the caller has made this context current."""
        source = self.custom_shader_source(graph, high_precision)
        candidate = QOpenGLShaderProgram(self)
        try:
            if not candidate.addShaderFromSourceCode(QOpenGLShader.Vertex, VERTEX_SHADER):
                raise RuntimeError(candidate.log())
            if not candidate.addShaderFromSourceCode(QOpenGLShader.Fragment, source):
                raise RuntimeError(candidate.log())
            if not candidate.link():
                raise RuntimeError(candidate.log())
            return candidate
        except Exception:
            candidate.removeAllShaders()
            candidate.deleteLater()
            raise

    def apply_custom_graph(self, graph, high_precision=None):
        # Compile and link a replacement before discarding the working program.
        requested = self.state.high_precision if high_precision is None else high_precision
        source = self.custom_shader_source(graph, requested)
        if not self.opengl_ready or not self.context():
            raise RuntimeError('OpenGL ещё не готов. Повторите после запуска рендерера.')
        self.makeCurrent()
        candidate = QOpenGLShaderProgram(self)
        try:
            if not candidate.addShaderFromSourceCode(QOpenGLShader.Vertex, VERTEX_SHADER):
                raise RuntimeError(candidate.log())
            if not candidate.addShaderFromSourceCode(QOpenGLShader.Fragment, source):
                raise RuntimeError(candidate.log())
            if not candidate.link():
                raise RuntimeError(candidate.log())
            old = self.program
            self.program = candidate
            self.refresh_uniform_locations()
            self.custom_graph = graph
            self.state.high_precision = requested
            self.state.custom_revision += 1
            self.history_key = None
            old.removeAllShaders()
            old.deleteLater()
            self.update()
        except Exception:
            candidate.removeAllShaders()
            candidate.deleteLater()
            raise
        finally:
            self.doneCurrent()

    # --------------------------------------------------------
    # RESIZE
    # --------------------------------------------------------

    def resizeGL(self, width, height):
        try:
            if self.context() is None:
                return

            dpr = self.devicePixelRatioF()

            self.context().functions().glViewport(
                0, 0, int(width * dpr), int(height * dpr)
            )

        except Exception:
            log("resizeGL ERROR:\n" + traceback.format_exc(), logging.ERROR)

    # --------------------------------------------------------
    # RENDER
    # --------------------------------------------------------

    def ensure_history(self, width, height):
        if self.history_size == (width, height) and len(self.history) == 2:
            return
        self.history = []
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setInternalTextureFormat(0x8814)  # GL_RGBA32F
        buffers = [QOpenGLFramebufferObject(width, height, fmt) for _ in range(2)]
        if not all(buffer.isValid() for buffer in buffers):
            raise RuntimeError("Не удалось создать RGBA32F буферы накопления")
        self.history = buffers
        self.history_size = (width, height)
        self.sample_count = 0
        self.history_key = None

    def paintGL(self):
        if self.export_size is None and not self.export_in_progress:
            self.frame_counter += 1
        if self.export_in_progress and self.export_size is None:
            return
        if not self.opengl_ready:
            return

        if self.failed:
            return

        try:
            context = self.context()

            if context is None:
                raise RuntimeError("OpenGL context исчез.")

            functions = context.functions()

            dpr = self.devicePixelRatioF()

            if self.export_size is not None:
                width, height = self.export_size
            else:
                width = max(1, int(self.width() * dpr))
                height = max(1, int(self.height() * dpr))

            functions.glViewport(0, 0, width, height)
            self.ensure_history(width, height)
            key = (width, height, tuple(vars(self.state).items()))
            if key != self.history_key or (self.state.animate and self.export_size is None):
                self.sample_count = 0
                self.history_key = key
            target = self.export_samples if self.export_size is not None else (1 if self.state.animate else max(1, self.state.samples))
            if self.sample_count >= target:
                self.display_history(functions)
                return
            index = self.sample_count % 2
            if not self.history[index].bind():
                raise RuntimeError("Не удалось привязать буфер накопления")
            functions.glDisable(0x0BE2)  # GL_BLEND
            functions.glDisable(0x0B71)  # GL_DEPTH_TEST
            if self.export_size is not None and self.export_tile is not None:
                functions.glEnable(0x0C11)  # GL_SCISSOR_TEST, full-frame viewport retained
                functions.glScissor(*self.export_tile)
            else:
                functions.glDisable(0x0C11)

            if not self.program.bind():
                raise RuntimeError(
                    "Shader program bind failed.\n" + self.program.log()
                )

            self.vao.bind()

            scale = 3.5 / max(self.state.zoom, 1e-12)

            functions.glUniform2f(
                self.loc_resolution, float(width), float(height)
            )

            functions.glUniform2f(
                self.loc_center,
                float(self.state.center_x),
                float(self.state.center_y),
            )

            if self.state.high_precision:
                functions.glUniform2f(self.program.uniformLocation('u_center_low'),
                    split_float(self.state.center_x)[1], split_float(self.state.center_y)[1])
                functions.glUniform2f(self.program.uniformLocation('u_fixed_c_low'),
                    split_float(self.state.fixed_c_x)[1], split_float(self.state.fixed_c_y)[1])
            functions.glUniform1f(self.loc_scale, float(scale))

            functions.glUniform1i(
                self.loc_iterations, int(self.state.iterations)
            )

            functions.glUniform1i(
                self.loc_normalization, int(self.state.normalization)
            )

            functions.glUniform1f(
                self.loc_strength, float(self.state.strength)
            )

            functions.glUniform1i(
                self.loc_allow_reflection,
                int(bool(self.state.allow_reflection)),
            )

            functions.glUniform1i(
                self.loc_initial, int(self.state.initial)
            )

            functions.glUniform1i(
                self.loc_color_mode, int(self.state.color_mode)
            )

            functions.glUniform1f(self.loc_time, float(self.elapsed))

            functions.glUniform1i(
                self.loc_animate, int(bool(self.state.animate))
            )

            self.set_scene_uniforms(functions)
            functions.glUniform1i(self.loc_formula, self.state.formula)
            functions.glUniform1i(self.loc_plane, self.state.plane)
            functions.glUniform2f(self.loc_fixed_c, self.state.fixed_c_x, self.state.fixed_c_y)
            functions.glUniform2f(self.loc_fixed_z, self.state.fixed_z_x, self.state.fixed_z_y)

            functions.glUniform1f(self.loc_geometry_ratio, self.state.geometry_ratio)
            functions.glUniform1f(self.loc_geometry_rotation, math.radians(self.state.geometry_rotation))

            offset = sample_offset(self.sample_count) if target > 1 else (0.0, 0.0)
            functions.glUniform2f(self.program.uniformLocation("u_jitter"), *offset)
            functions.glUniform1i(self.program.uniformLocation("u_sample_count"), self.sample_count)
            functions.glUniform1i(self.program.uniformLocation("u_palette"), self.state.palette)
            functions.glUniform1f(self.program.uniformLocation("u_threshold"), self.state.threshold)
            functions.glUniform3f(self.program.uniformLocation("u_color_low"), *self.state.color_low)
            functions.glUniform3f(self.program.uniformLocation("u_color_high"), *self.state.color_high)
            functions.glActiveTexture(0x84C0)  # GL_TEXTURE0
            functions.glBindTexture(0x0DE1, self.history[1 - index].texture())
            functions.glUniform1i(self.program.uniformLocation("u_history"), 0)
            functions.glDrawArrays(0x0004, 0, 3)
            self.vao.release()
            self.program.release()
            functions.glDisable(0x0C11)
            # Never swap accumulation buffers until every pixel of this sample is written.
            if self.export_size is None or self.export_tile is None or self.export_tile_last:
                self.sample_count += 1
            if self.export_size is None or self.sample_count >= target:
                self.display_history(functions)
            # Bound driver queue depth: a single tile may block, not an entire frame.
            if self.export_size is not None and self.export_sync_gpu:
                functions.glFinish()

        except Exception:
            try:
                if self.context(): self.context().functions().glDisable(0x0C11)
            except Exception:
                pass
            text = traceback.format_exc()
            log("paintGL() ERROR:\n" + text, logging.ERROR)
            self.debug_panel.set_status("ОШИБКА paintGL")
            self.failed = True

            try:
                if self.vao is not None:
                    self.vao.release()
            except Exception:
                pass

            try:
                if self.program is not None:
                    self.program.release()
            except Exception:
                pass

    def display_history(self, functions):
        # QOpenGLWidget renders into its own FBO, not framebuffer zero.
        destination = self.export_framebuffer.handle() if self.export_framebuffer is not None else self.defaultFramebufferObject()
        functions.glBindFramebuffer(0x8D40, destination)
        # The display shader performs explicit sRGB/PQ encoding itself.
        functions.glDisable(0x8DB9)  # GL_FRAMEBUFFER_SRGB
        if not self.display_program.bind():
            raise RuntimeError(self.display_program.log())
        self.vao.bind()
        functions.glActiveTexture(0x84C0)
        functions.glBindTexture(0x0DE1, self.history[(self.sample_count - 1) % 2].texture())
        functions.glUniform1i(self.display_program.uniformLocation("u_image"), 0)
        functions.glUniform1i(self.display_program.uniformLocation("u_binary"), int(self.state.palette == 1))
        functions.glUniform1i(self.display_program.uniformLocation("u_hdr"), int(self.export_hdr))
        functions.glUniform1f(self.display_program.uniformLocation("u_hdr_peak"), self.export_hdr_peak)
        functions.glDrawArrays(0x0004, 0, 3)
        self.vao.release()
        self.display_program.release()

    # ========================================================
    # CAMERA
    # ========================================================

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.last_mouse = event.position().toPoint()
        elif event.button() == Qt.RightButton:
            self.reset_camera()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = False

    def mouseMoveEvent(self, event):
        if not self.dragging:
            return

        pos = event.position().toPoint()
        delta = pos - self.last_mouse
        self.last_mouse = pos

        scale = 3.5 / max(self.state.zoom, 1e-12)

        aspect = self.width() / max(self.height(), 1)

        if self.scene.enabled and self.scene_panel is not None and self.scene_panel.move_object.isChecked():
            obj = self.scene_panel.selected_object()
            if obj is not None:
                obj.x += delta.x() * 2.0 * scale / max(self.height(), 1)
                obj.y -= delta.y() * 2.0 * scale / max(self.height(), 1)
                self.scene_panel.refresh_fields()
                self.scene_changed()
            return

        self.state.center_x -= (
            delta.x() / max(self.width(), 1)
        ) * 2.0 * scale * aspect

        self.state.center_y += (
            delta.y() / max(self.height(), 1)
        ) * 2.0 * scale

        self.update()

    def wheelEvent(self, event):
        cursor = event.position()

        aspect = self.width() / max(self.height(), 1)

        nx = (cursor.x() / max(self.width(), 1)) * 2.0 - 1.0
        ny = 1.0 - (cursor.y() / max(self.height(), 1)) * 2.0

        nx *= aspect

        scale_before = 3.5 / max(self.state.zoom, 1e-12)

        before_x = self.state.center_x + nx * scale_before
        before_y = self.state.center_y + ny * scale_before

        if event.angleDelta().y() > 0:
            zoom_factor = 1.0 / 0.82
        else:
            zoom_factor = 0.82

        self.state.zoom = max(
            1e-12, min(1e12, self.state.zoom * zoom_factor)
        )

        scale_after = 3.5 / max(self.state.zoom, 1e-12)

        after_x = self.state.center_x + nx * scale_after
        after_y = self.state.center_y + ny * scale_after

        self.state.center_x += before_x - after_x
        self.state.center_y += before_y - after_y

        self.update()

    def reset_camera(self):
        self.state.center_x = -0.5
        self.state.center_y = 0.0
        self.state.zoom = 1.0

        self.update()


# ============================================================
# CONTROL PANEL
# ============================================================

class Controls(QWidget):

    ZOOM_SLIDER_MIN = -1000
    ZOOM_SLIDER_MAX = 1000

    # ------------------------------------------------
    # STRENGTH — нелинейный (кубический) слайдер.
    #
    # Диапазон слайдера: -1000 .. 1000 (целые тики).
    # t = slider / 1000   → t ∈ [-1, 1]
    # strength = sign(t) * |t|^3 * STRENGTH_MAX
    #
    # Благодаря кубической зависимости:
    #   - вблизи нуля (где происходит самое интересное)
    #     шаг слайдера даёт очень мелкие изменения strength,
    #   - на краях диапазона один тик слайдера соответствует
    #     огромному изменению strength,
    # что позволяет одним и тем же слайдером удобно управлять
    # диапазоном от долей сотых до тысяч.
    # ------------------------------------------------

    STRENGTH_MAX = 10000.0
    STRENGTH_SLIDER_MIN = -1000
    STRENGTH_SLIDER_MAX = 1000

    def __init__(self, state, fractal):
        super().__init__()

        self.state = state
        self.fractal = fractal
        self.random_candidates = []
        self.graph_editor = None
        self.complex_iterations = state.iterations if not (8 <= state.formula <= 11) else 100
        self.geometry_iterations = state.iterations if 8 <= state.formula <= 11 else 5
        self.triangle_ratio = state.geometry_ratio if state.formula == 8 else 2.0
        self.square_ratio = state.geometry_ratio if 9 <= state.formula <= 11 else 3.0

        layout = QVBoxLayout(self)

        title = QLabel("NORMALIZED MANDELBROT")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title)

        help_label = QLabel(
            "ЛКМ — движение\nКолесо — zoom\nПКМ — сброс камеры"
        )
        help_label.setStyleSheet("color: #9ca3af;")
        layout.addWidget(help_label)

        # ----------------------------------------------------
        # MAIN PARAMETERS
        # ----------------------------------------------------

        params_box = QGroupBox("Параметры")
        form = QFormLayout(params_box)

        self.formula = QComboBox()
        self.formula.addItems([
            "Квадратичный (Mandelbrot / Julia)", "Кубический", "Четвёртая степень",
            "Burning Ship", "Tricorn", "Buffalo", "Perpendicular Ship", "Celtic",
            "Треугольник Серпинского", "Ковёр Серпинского", "Пыль Кантора", "Фрактал Виксека",
            "Свой фрактал (узлы)", "Риман: поиск нулей ζ (метод Ньютона)",
        ])
        self.formula.setCurrentIndex(state.formula)
        self.formula.currentIndexChanged.connect(self.change_formula)
        form.addRow("Фрактал:", self.formula)
        self.zeta_view_button = QPushButton("Риман: вид первого нуля")
        self.zeta_view_button.setToolTip('Область Im(s) ≈ 12–26, около первых трёх нетривиальных нулей. FP32.')
        self.zeta_view_button.clicked.connect(self.zeta_view)
        form.addRow('', self.zeta_view_button)
        zeta_help = QLabel('Поиск нулей ζ методом Ньютона (FP32): зелёный — ошибка вычисления; тёмный — нет подтверждённой сходимости. Это не проверка гипотезы.')
        zeta_help.setWordWrap(True); form.addRow('', zeta_help)
        self.edit_graph_button = QPushButton("Редактировать граф узлов…")
        self.edit_graph_button.clicked.connect(self.edit_graph)
        form.addRow("", self.edit_graph_button)
        geometry_help = QLabel("Для геометрических фракталов: глубина, коэффициент и поворот. Остальные настройки относятся к комплексным формулам.")
        geometry_help.setWordWrap(True)
        form.addRow("", geometry_help)
        self.geometry_ratio = QDoubleSpinBox()
        self.geometry_ratio.setRange(2.0, 5.0)
        self.geometry_ratio.setDecimals(3)
        self.geometry_ratio.setSingleStep(0.05)
        self.geometry_ratio.setValue(state.geometry_ratio)
        self.geometry_ratio.valueChanged.connect(self.change_geometry_ratio)
        form.addRow("Коэффициент копий:", self.geometry_ratio)
        self.geometry_rotation = QDoubleSpinBox()
        self.geometry_rotation.setRange(-180.0, 180.0)
        self.geometry_rotation.setSuffix("°")
        self.geometry_rotation.setValue(state.geometry_rotation)
        self.geometry_rotation.valueChanged.connect(lambda value: self.set_parameter("geometry_rotation", value))
        form.addRow("Поворот:", self.geometry_rotation)

        self.plane = QComboBox()
        self.plane.addItems([
            "c: Re / Im (параметры)", "z₀: Re / Im (Julia)",
            "Re(c) / сила", "Im(c) / сила",
            "Re(z₀) / Re(c)", "Im(z₀) / Im(c)",
        ])
        self.plane.setCurrentIndex(state.plane)
        self.plane.currentIndexChanged.connect(lambda value: self.set_parameter("plane", value))
        form.addRow("Плоскость X / Y:", self.plane)

        self.fixed_spins = []
        for label, name in [("Фикс. Re(c):", "fixed_c_x"),
                            ("Фикс. Im(c):", "fixed_c_y"),
                            ("Фикс. Re(z₀):", "fixed_z_x"),
                            ("Фикс. Im(z₀):", "fixed_z_y")]:
            spin = QDoubleSpinBox()
            spin.setRange(-10000.0, 10000.0)
            spin.setDecimals(6)
            spin.setSingleStep(0.01)
            spin.setValue(getattr(state, name))
            spin.valueChanged.connect(lambda value, key=name: self.set_parameter(key, value))
            form.addRow(label, spin)
            self.fixed_spins.append(spin)

        # Iterations

        self.iterations = QSlider(Qt.Horizontal)
        self.iterations.setRange(5, 2000)
        self.iterations.setValue(self.state.iterations)
        self.iterations.valueChanged.connect(self.change_iterations)

        iteration_layout = QHBoxLayout()
        iteration_layout.addWidget(self.iterations)

        self.iteration_value = QLabel(str(self.state.iterations))
        iteration_layout.addWidget(self.iteration_value)

        form.addRow("Iterations:", iteration_layout)

        # Zoom — log slider + exact spinbox

        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(
            self.ZOOM_SLIDER_MIN, self.ZOOM_SLIDER_MAX
        )
        self.zoom_slider.setValue(self._zoom_to_slider(self.state.zoom))
        self.zoom_slider.valueChanged.connect(self.change_zoom_slider)

        form.addRow("Zoom (слайдер):", self.zoom_slider)

        self.zoom_spin = QDoubleSpinBox()
        self.zoom_spin.setRange(1e-12, 1e12)
        self.zoom_spin.setDecimals(10)
        self.zoom_spin.setSingleStep(0.1)
        self.zoom_spin.setValue(self.state.zoom)
        self.zoom_spin.valueChanged.connect(self.change_zoom_spin)

        form.addRow("Zoom (точно):", self.zoom_spin)
        self.high_precision = QCheckBox('FP64: глубокий зум (медленнее)')
        self.high_precision.setChecked(state.high_precision)
        self.high_precision.setToolTip('GPU FP64: комплексные формулы, плоскости c/Julia, рациональная нормализация или без неё. Другие режимы остаются FP32.')
        self.high_precision.toggled.connect(self.change_precision)
        form.addRow('', self.high_precision)
        self.precision_info = QLabel('')
        self.precision_info.setWordWrap(True)
        form.addRow('', self.precision_info)

        # Normalization

        self.normalization = QComboBox()
        self.normalization.addItems(
            [
                "r / (1 + r)",
                "tanh(r)",
                "1 - exp(-r)",
                "r / sqrt(1 + r²)",
                "Clamp r ≤ 1",
                "Без нормализации",
            ]
        )
        self.normalization.setCurrentIndex(self.state.normalization)
        self.normalization.currentIndexChanged.connect(
            self.change_normalization
        )

        form.addRow("Нормализация:", self.normalization)

        # ------------------------------------------------
        # STRENGTH — нелинейный слайдер + точный спинбокс
        # с 6 знаками после запятой, диапазон -1000..1000.
        # ------------------------------------------------

        self.strength_slider = QSlider(Qt.Horizontal)
        self.strength_slider.setRange(
            self.STRENGTH_SLIDER_MIN, self.STRENGTH_SLIDER_MAX
        )
        self.strength_slider.setValue(
            self._strength_to_slider(self.state.strength)
        )
        self.strength_slider.valueChanged.connect(
            self.change_strength_slider
        )

        form.addRow("Сила (слайдер):", self.strength_slider)

        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(
            -self.STRENGTH_MAX, self.STRENGTH_MAX
        )
        self.strength_spin.setDecimals(6)
        self.strength_spin.setSingleStep(0.000001)
        self.strength_spin.setValue(self.state.strength)
        self.strength_spin.valueChanged.connect(
            self.change_strength_spin
        )

        form.addRow("Сила (точно):", self.strength_spin)

        # Allow reflection

        self.allow_reflection = QCheckBox(
            "Разрешить отражение (finalR < 0)"
        )
        self.allow_reflection.setChecked(self.state.allow_reflection)
        self.allow_reflection.toggled.connect(
            self.change_allow_reflection
        )

        form.addRow("", self.allow_reflection)

        # Initial Z

        self.initial = QComboBox()
        self.initial.addItems(
            [
                "z₀ = 0",
                "z₀ = c",
                "случайное z₀",
            ]
        )
        self.initial.setCurrentIndex(self.state.initial)
        self.initial.currentIndexChanged.connect(self.change_initial)

        form.addRow("Начальное Z:", self.initial)

        # Color mode

        self.color_mode = QComboBox()
        self.color_mode.addItems(
            [
                "Средний радиус",
                "Последний радиус",
                "Активность",
                "Угол",
                "Время выхода (радиус 4)",
            ]
        )
        self.color_mode.setCurrentIndex(self.state.color_mode)
        self.color_mode.currentIndexChanged.connect(self.change_color_mode)

        form.addRow("Окрашивание:", self.color_mode)

        # Sampling and palette are independent from the orbit statistic.
        self.samples = QComboBox()
        for count in (1, 8, 16, 32, 64):
            self.samples.addItem(f"{count} выборок", count)
        self.samples.setCurrentIndex(self.samples.findData(state.samples))
        self.samples.currentIndexChanged.connect(lambda _: self.set_parameter("samples", self.samples.currentData()))
        form.addRow("Сглаживание:", self.samples)

        self.palette = QComboBox()
        self.palette.addItems(["Своя палитра", "Чёрно-белый (строго)", "Чёрно-белый градиент"])
        self.palette.setCurrentIndex(state.palette)
        self.palette.currentIndexChanged.connect(lambda value: self.set_parameter("palette", value))
        form.addRow("Палитра:", self.palette)
        self.color_buttons = {}
        for label, name in [("Тёмный цвет:", "color_low"), ("Светлый цвет:", "color_high")]:
            button = QPushButton()
            self.update_color_button(button, getattr(state, name))
            button.clicked.connect(lambda checked=False, key=name, btn=button: self.choose_color(key, btn))
            form.addRow(label, button)
            self.color_buttons[name] = button
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.0, 1.0)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(state.threshold)
        self.threshold.valueChanged.connect(lambda value: self.set_parameter("threshold", value))
        form.addRow("Порог Ч/Б:", self.threshold)

        # Center X / Y

        self.center_x = QDoubleSpinBox()
        self.center_x.setRange(-1.0e9, 1.0e9)
        self.center_x.setDecimals(15)
        self.center_x.setSingleStep(0.01)
        self.center_x.setValue(self.state.center_x)
        self.center_x.valueChanged.connect(self.change_center_x)

        form.addRow("Центр X:", self.center_x)

        self.center_y = QDoubleSpinBox()
        self.center_y.setRange(-1.0e9, 1.0e9)
        self.center_y.setDecimals(15)
        self.center_y.setSingleStep(0.01)
        self.center_y.setValue(self.state.center_y)
        self.center_y.valueChanged.connect(self.change_center_y)

        form.addRow("Центр Y:", self.center_y)

        # Animate

        self.animate = QCheckBox("Лёгкая анимация")
        self.animate.setChecked(self.state.animate)
        self.animate.toggled.connect(self.change_animate)

        form.addRow("", self.animate)

        layout.addWidget(params_box)

        # ----------------------------------------------------
        # PRESETS
        # ----------------------------------------------------

        presets_box = QGroupBox("Пресеты")
        self.presets_box = presets_box
        presets_layout = QVBoxLayout(presets_box)

        presets = [
            ("Rational / Average", 0, 1.0, 0, 0),
            ("Tanh / Final", 1, 1.0, 0, 1),
            ("Exp / Activity", 2, 1.0, 0, 2),
            ("Power / Angle", 3, 1.0, 0, 3),
            ("Clamp / Average", 4, 1.0, 0, 0),
            ("Classic (none) / Final", 5, 1.0, 0, 1),
            ("Random Z0 / Activity", 0, 0.8, 2, 2),
            ("Точное число (1.363282)", 0, 1.363282, 0, 3),
            ("Огромная сила (50.0)", 0, 50.0, 0, 2),
            ("Экстремальная сила (500.0)", 0, 500.0, 0, 2),
            ("Отрицательный разгон (-0.5)", 0, -0.5, 0, 2),
            ("Сильный разгон + отражение (-50.0)", 0, -50.0, 0, 2),
        ]

        for name, norm, strength, initial, color in presets:
            button = QPushButton(name)
            button.clicked.connect(
                lambda checked=False,
                n=norm,
                s=strength,
                i=initial,
                c=color: self.apply_preset(n, s, i, c)
            )
            presets_layout.addWidget(button)

        layout.addWidget(presets_box)

        # ----------------------------------------------------
        # RESET
        # ----------------------------------------------------

        reset_button = QPushButton("Сбросить камеру")
        reset_button.clicked.connect(self.reset_and_sync)
        layout.addWidget(reset_button)

        layout.addStretch()

        # ----------------------------------------------------
        # SYNC TIMER
        # ----------------------------------------------------

        self.sync_timer = QTimer(self)
        self.sync_timer.timeout.connect(self.sync_from_state)
        self.sync_timer.start(200)
        self.update_formula_controls()
        self.update_precision_info()

    # ----------------------------------------------------
    # ZOOM <-> SLIDER
    # ----------------------------------------------------

    def _zoom_to_slider(self, zoom):
        zoom = max(zoom, 1e-12)
        exponent = math.log10(zoom)
        value = int(round(exponent * 100))
        return max(
            self.ZOOM_SLIDER_MIN, min(self.ZOOM_SLIDER_MAX, value)
        )

    def _slider_to_zoom(self, value):
        exponent = value / 100.0
        return 10.0 ** exponent

    # ----------------------------------------------------
    # STRENGTH <-> SLIDER (кубическая шкала)
    # ----------------------------------------------------

    def _strength_to_slider(self, strength):
        strength = max(
            -self.STRENGTH_MAX, min(self.STRENGTH_MAX, strength)
        )

        t = strength / self.STRENGTH_MAX  # -1..1

        sign = 1.0 if t >= 0 else -1.0

        cube_root = (abs(t)) ** (1.0 / 3.0)

        value = int(round(sign * cube_root * self.STRENGTH_SLIDER_MAX))

        return max(
            self.STRENGTH_SLIDER_MIN,
            min(self.STRENGTH_SLIDER_MAX, value),
        )

    def _slider_to_strength(self, value):
        t = value / self.STRENGTH_SLIDER_MAX  # -1..1

        sign = 1.0 if t >= 0 else -1.0

        strength = sign * (abs(t) ** 3) * self.STRENGTH_MAX

        return strength

    # ----------------------------------------------------
    # HANDLERS
    # ----------------------------------------------------

    @staticmethod
    def update_color_button(button, rgb):
        color = QColor.fromRgbF(*rgb)
        button.setText(color.name())
        button.setStyleSheet(f"background-color: {color.name()}; color: {'black' if color.lightnessF() > 0.5 else 'white'};")

    def choose_color(self, name, button):
        current = QColor.fromRgbF(*getattr(self.state, name))
        color = QColorDialog.getColor(current, self, "Выберите цвет")
        if color.isValid():
            rgb = (color.redF(), color.greenF(), color.blueF())
            self.set_parameter(name, rgb)
            self.update_color_button(button, rgb)

    def set_parameter(self, name, value):
        setattr(self.state, name, value)
        self.update_precision_info()
        self.fractal.update()

    def change_formula(self, value, open_editor=True):
        previous = self.state.formula
        if not (8 <= previous <= 11):
            self.complex_iterations = self.state.iterations
        else:
            self.geometry_iterations = self.state.iterations
        self.state.formula = value
        self.update_precision_info()
        self.update_formula_controls()
        self.fractal.update()
        if value == 12 and open_editor:
            self.edit_graph()

    def zeta_view(self):
        self.formula.setCurrentIndex(13)
        self.center_x.setValue(3.5)
        self.center_y.setValue(19.0)
        self.zoom_spin.setValue(0.5)

    def create_graph_preview(self):
        state = copy.deepcopy(self.state)
        state.formula = 12
        state.samples = min(state.samples, 8)
        state.animate = False
        preview = MandelbrotWidget(state, self.fractal.debug_panel, is_preview=True)
        preview.setMinimumSize(280, 190)
        preview.setMaximumHeight(260)
        return preview

    def apply_graph_from_editor(self, graph):
        # Compilation can fail; switch the selected fractal only after success.
        self.fractal.apply_custom_graph(graph)
        if self.state.formula != 12:
            self.formula.blockSignals(True)
            self.formula.setCurrentIndex(12)
            self.formula.blockSignals(False)
            self.change_formula(12, open_editor=False)

    def edit_graph(self):
        if self.graph_editor is not None:
            if self.graph_editor.isMinimized():
                self.graph_editor.showNormal()
            else:
                self.graph_editor.show()
            self.graph_editor.raise_()
            self.graph_editor.activateWindow()
            return
        dialog = GraphEditor(self.fractal.custom_graph, self, self.apply_graph_from_editor,
                             self.create_graph_preview, self.random_candidates)
        self.graph_editor = dialog
        dialog.setWindowModality(Qt.NonModal)
        dialog.finished.connect(self.graph_editor_finished)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        log("Редактор узлов открыт (немодальное окно).")

    def graph_editor_finished(self, result):
        dialog = self.graph_editor
        if dialog is None:
            return
        self.random_candidates = copy.deepcopy(dialog.candidates)
        self.graph_editor = None
        dialog.deleteLater()
        log("Редактор узлов закрыт; список кандидатов сохранён в сеансе.")

    def update_formula_controls(self):
        geometric = 8 <= self.state.formula <= 11
        self.iterations.blockSignals(True)
        self.iterations.setRange(0, 16) if geometric else self.iterations.setRange(5, 2000)
        self.iterations.setValue(self.geometry_iterations if geometric else self.complex_iterations)
        self.iterations.blockSignals(False)
        self.change_iterations(self.iterations.value())
        self.geometry_ratio.blockSignals(True)
        self.geometry_ratio.setRange(2.0 if self.state.formula == 8 else 3.0, 5.0)
        self.geometry_ratio.setValue(self.triangle_ratio if self.state.formula == 8 else self.square_ratio)
        self.geometry_ratio.blockSignals(False)
        if geometric:
            self.state.geometry_ratio = self.geometry_ratio.value()
        self.edit_graph_button.setEnabled(self.state.formula == 12)
        self.plane.setEnabled(not geometric and self.state.formula != 13)
        self.initial.setEnabled(not geometric and self.state.formula != 13)
        self.geometry_ratio.setEnabled(geometric)
        self.geometry_rotation.setEnabled(geometric)
        for widget in [self.plane, *self.fixed_spins, self.normalization,
                       self.strength_slider, self.strength_spin, self.allow_reflection,
                       self.initial, self.color_mode, self.presets_box]:
            widget.setEnabled(not geometric)
        if self.state.formula == 13:
            self.plane.setEnabled(False); self.initial.setEnabled(False)
            for spin in [*self.fixed_spins, self.normalization, self.strength_slider, self.strength_spin,
                         self.allow_reflection, self.color_mode, self.presets_box]: spin.setEnabled(False)
        self.sync_scene_controls()

    def sync_scene_controls(self):
        # Scene normalization is independent of the inactive standalone formula.
        scene = getattr(self.fractal, 'scene', None)
        scene_on = bool(scene and scene.enabled)
        enabled = scene_on or (self.state.formula != 13 and not 8 <= self.state.formula <= 11)
        for widget in (self.normalization, self.strength_slider, self.strength_spin,
                       self.allow_reflection, self.color_mode, self.presets_box):
            widget.setEnabled(enabled)

    def change_geometry_ratio(self, value):
        if self.state.formula == 8:
            self.triangle_ratio = value
        else:
            self.square_ratio = value
        self.set_parameter("geometry_ratio", value)

    def update_precision_info(self):
        scene = getattr(self.fractal, 'scene', None)
        if not self.state.high_precision:
            self.precision_info.setText('Точность: FP32')
        elif scene is not None and scene.enabled:
            if scene_supports_fp64(scene, self.state.normalization):
                self.precision_info.setText('Сцена: FP64 для координат и встроенных орбит; окраска FP32.')
            else:
                self.precision_info.setText('Сцена: FP32. FP64 требует встроенных формул и рациональной нормализации или её отсутствия.')
        elif (self.state.formula < 8 and self.state.plane in (0, 1) and
              self.state.normalization in (0, 5) and self.state.initial != 2):
            self.precision_info.setText('Точность: FP64 (комплексные орбиты)')
        else:
            self.precision_info.setText('В этом режиме используется FP32: FP64 доступна для формул 0–7, плоскостей c/Julia, рациональной нормализации или без неё, z₀ не случайное.')

    def change_precision(self, enabled):
        try:
            self.fractal.apply_custom_graph(self.fractal.custom_graph, high_precision=bool(enabled))
        except Exception as exc:
            self.high_precision.blockSignals(True)
            self.high_precision.setChecked(self.state.high_precision)
            self.high_precision.blockSignals(False)
            QMessageBox.warning(self, 'FP64 недоступна', 'GPU или драйвер не поддерживает этот режим, либо рендерер ещё не готов.\n' + str(exc))
        self.update_precision_info()

    def change_iterations(self, value):
        self.state.iterations = int(value)
        self.iteration_value.setText(str(value))
        self.fractal.update()

    def change_zoom_slider(self, value):
        zoom = self._slider_to_zoom(value)
        self.state.zoom = zoom

        self.zoom_spin.blockSignals(True)
        self.zoom_spin.setValue(zoom)
        self.zoom_spin.blockSignals(False)

        self.fractal.update()

    def change_zoom_spin(self, value):
        self.state.zoom = float(value)

        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(self._zoom_to_slider(value))
        self.zoom_slider.blockSignals(False)

        self.fractal.update()

    def change_normalization(self, value):
        self.state.normalization = int(value)
        self.update_precision_info()
        self.fractal.update()

    def change_strength_slider(self, value):
        strength = self._slider_to_strength(value)
        self.state.strength = strength

        self.strength_spin.blockSignals(True)
        self.strength_spin.setValue(strength)
        self.strength_spin.blockSignals(False)

        self.fractal.update()

    def change_strength_spin(self, value):
        strength = float(value)
        self.state.strength = strength

        self.strength_slider.blockSignals(True)
        self.strength_slider.setValue(
            self._strength_to_slider(strength)
        )
        self.strength_slider.blockSignals(False)

        self.fractal.update()

    def change_allow_reflection(self, value):
        self.state.allow_reflection = bool(value)
        self.fractal.update()

    def change_initial(self, value):
        self.state.initial = int(value)
        self.update_precision_info()
        self.fractal.update()

    def change_color_mode(self, value):
        self.state.color_mode = int(value)
        self.fractal.update()

    def change_center_x(self, value):
        self.state.center_x = float(value)
        self.fractal.update()

    def change_center_y(self, value):
        self.state.center_y = float(value)
        self.fractal.update()

    def change_animate(self, value):
        self.state.animate = bool(value)
        self.fractal.update()

    def apply_preset(self, normalization, strength, initial, color_mode):
        self.normalization.setCurrentIndex(normalization)

        # Устанавливаем через спинбокс — это автоматически
        # синхронизирует и слайдер через change_strength_spin.
        self.strength_spin.setValue(strength)

        self.initial.setCurrentIndex(initial)
        self.color_mode.setCurrentIndex(color_mode)

    def reset_and_sync(self):
        self.fractal.reset_camera()
        self.sync_from_state()

    def sync_animation_state(self):
        """Update controls without triggering editing signals or opening dialogs."""
        geometric = 8 <= self.state.formula <= 11
        if geometric:
            self.geometry_iterations = self.state.iterations
            if self.state.formula == 8: self.triangle_ratio = self.state.geometry_ratio
            else: self.square_ratio = self.state.geometry_ratio
        else:
            self.complex_iterations = self.state.iterations
        self.iterations.blockSignals(True)
        self.iterations.setRange(0, 16) if geometric else self.iterations.setRange(0, 2000)
        self.iterations.setValue(self.state.iterations)
        self.iterations.blockSignals(False)
        self.iteration_value.setText(str(self.state.iterations))
        widgets = [
            (self.formula, self.state.formula, 'setCurrentIndex'),
            (self.plane, self.state.plane, 'setCurrentIndex'),
            (self.normalization, self.state.normalization, 'setCurrentIndex'),
            (self.initial, self.state.initial, 'setCurrentIndex'),
            (self.color_mode, self.state.color_mode, 'setCurrentIndex'),
            (self.palette, self.state.palette, 'setCurrentIndex'),
            (self.samples, self.samples.findData(self.state.samples), 'setCurrentIndex'),
            (self.animate, self.state.animate, 'setChecked'),
            (self.allow_reflection, self.state.allow_reflection, 'setChecked'),
            (self.strength_spin, self.state.strength, 'setValue'),
            (self.strength_slider, self._strength_to_slider(self.state.strength), 'setValue'),
            (self.geometry_rotation, self.state.geometry_rotation, 'setValue'),
            (self.threshold, self.state.threshold, 'setValue'),
        ]
        for spin, name in zip(self.fixed_spins, ('fixed_c_x', 'fixed_c_y', 'fixed_z_x', 'fixed_z_y')):
            widgets.append((spin, getattr(self.state, name), 'setValue'))
        self.geometry_ratio.blockSignals(True)
        self.geometry_ratio.setRange(2.0 if self.state.formula == 8 else 3.0, 5.0)
        self.geometry_ratio.setValue(self.state.geometry_ratio)
        self.geometry_ratio.blockSignals(False)
        for widget, value, setter in widgets:
            widget.blockSignals(True); getattr(widget, setter)(value); widget.blockSignals(False)
        for name, button in self.color_buttons.items(): self.update_color_button(button, getattr(self.state, name))
        self.edit_graph_button.setEnabled(self.state.formula == 12)
        self.update_precision_info()
        self.geometry_ratio.setEnabled(geometric); self.geometry_rotation.setEnabled(geometric)
        for widget in [self.plane, *self.fixed_spins, self.normalization, self.strength_slider,
                       self.strength_spin, self.allow_reflection, self.initial, self.color_mode, self.presets_box]:
            widget.setEnabled(not geometric)
        if self.state.formula == 13:
            self.plane.setEnabled(False); self.initial.setEnabled(False)
            for spin in [*self.fixed_spins, self.normalization, self.strength_slider, self.strength_spin,
                         self.allow_reflection, self.color_mode, self.presets_box]: spin.setEnabled(False)
        self.sync_scene_controls()
        self.sync_from_state()

    def sync_from_state(self):
        self.center_x.blockSignals(True)
        self.center_x.setValue(self.state.center_x)
        self.center_x.blockSignals(False)

        self.center_y.blockSignals(True)
        self.center_y.setValue(self.state.center_y)
        self.center_y.blockSignals(False)

        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(self._zoom_to_slider(self.state.zoom))
        self.zoom_slider.blockSignals(False)

        self.zoom_spin.blockSignals(True)
        self.zoom_spin.setValue(self.state.zoom)
        self.zoom_spin.blockSignals(False)


# ============================================================
# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.resize(1500, 900)
        self.setWindowTitle("NetBrot — starting...")

        self.state = FractalState()

        self.debug = DebugPanel()

        global DEBUG_PANEL
        DEBUG_PANEL = self.debug

        self.fractal = MandelbrotWidget(self.state, self.debug)
        self.controls = Controls(self.state, self.fractal)
        from scene_ui import ScenePanel
        self.scene_panel = ScenePanel(self.fractal)
        self.fractal.scene_panel = self.scene_panel
        self.fractal.precision_callback = self.controls.update_precision_info
        self.fractal.scene_controls_callback = self.controls.sync_scene_controls
        self.controls.layout().insertWidget(2, self.scene_panel)

        self.controls.setMinimumWidth(360)
        self.controls.setMaximumWidth(460)

        top = QSplitter(Qt.Horizontal)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.controls)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(480)
        top.addWidget(scroll)
        top.addWidget(self.fractal)
        top.setSizes([350, 1100])
        top.setStretchFactor(1, 1)

        root = QSplitter(Qt.Vertical)
        root.addWidget(top)
        self.timeline_panel = TimelinePanel(self.state, self.apply_timeline_values, self.export_animation)
        self.timeline_panel.extra_values = lambda: scene_values(self.fractal.scene)
        self.scene_panel.timeline_panel = self.timeline_panel
        root.addWidget(self.timeline_panel)
        root.addWidget(self.debug)
        root.setSizes([650, 150, 100])

        self.setCentralWidget(root)

    def apply_timeline_values(self, values):
        for name, value in values.items():
            if hasattr(self.state, name): setattr(self.state, name, value)
        self.controls.sync_animation_state()
        before = scene_values(self.fractal.scene)
        apply_scene_values(self.fractal.scene, values)
        if scene_values(self.fractal.scene) != before:
            self.fractal.scene_changed()
            self.scene_panel.refresh_fields()
            self.scene_panel.loading = True
            try: self.scene_panel.coupling.setValue(self.fractal.scene.coupling)
            finally: self.scene_panel.loading = False
        if hasattr(self, 'timeline_panel'):
            self.fractal.elapsed = self.timeline_panel.current
        self.fractal.update()

    def export_animation(self, timeline):
        from animation_export import ExportDialog, AnimationExport
        dialog = ExportDialog(timeline.duration, self, self.state.high_precision)
        if not dialog.exec(): return
        if not self.fractal.opengl_ready or self.fractal.failed:
            QMessageBox.warning(self, 'Экспорт', 'Рендерер OpenGL ещё не готов или завершился с ошибкой.')
            return
        options = dialog.options()
        if options['high_precision'] and self.fractal.scene.enabled:
            norms = [self.state.normalization] + [key.value for key in timeline.tracks.get('normalization', [])]
            if any(not scene_supports_fp64(self.fractal.scene, n) for n in norms):
                reply = QMessageBox.question(self, 'FP64 и Fractal Mix', 'FP64 в сцене поддерживает только встроенные полиномиальные формулы и рациональную нормализацию или её отсутствие; ζ и графы не поддерживают FP64. В остальных режимах вся сцена переключается в FP32. Продолжить?')
                if reply != QMessageBox.Yes: return
        elif options['high_precision']:
            from deep_precision import unsupported_times
            unsupported = unsupported_times(timeline, vars(self.state))
            if unsupported:
                first = unsupported[0]
                reply = QMessageBox.question(self, 'FP64 не для всех режимов',
                    f'Начиная с {first:g} с некоторые ключи используют формулу, плоскость или нормализацию без FP64. Для них будет FP32. Продолжить?')
                if reply != QMessageBox.Yes: return
        self.export_job = AnimationExport(self.fractal, timeline, options, self)
        self.export_job.start()

    def closeEvent(self, event):
        if hasattr(self, 'timeline_panel'): self.timeline_panel.stop()
        if getattr(self, 'export_job', None) is not None and self.export_job.active:
            self.export_job.cancel()
        # Stop an active generator before Qt destroys its editor/QThread parent.
        if self.controls.graph_editor is not None:
            self.controls.graph_editor.reject()
        super().closeEvent(event)


# ============================================================
# STYLE
# ============================================================

STYLE = """

QWidget {
    background: #15171c;
    color: #e6e9ef;
    font-family: "Segoe UI";
    font-size: 10pt;
}


QGroupBox {
    border: 1px solid #343941;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 12px;
}


QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}


QPushButton {
    background: #20242b;
    border: 1px solid #3b414b;
    border-radius: 6px;
    padding: 7px;
}


QPushButton:hover {
    background: #2a3039;
}


QPushButton:pressed {
    background: #15181d;
}


QComboBox,
QDoubleSpinBox {
    background: #20242b;
    border: 1px solid #3b414b;
    border-radius: 6px;
    padding: 5px;
}


QSlider::groove:horizontal {
    height: 5px;
    background: #303640;
    border-radius: 2px;
}


QSlider::handle:horizontal {
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #d6dae2;
}


QTextEdit {
    border: 1px solid #30343b;
}

"""


# ============================================================
# MAIN
# ============================================================

def main():
    try:
        log("Запуск NetBrot...")
        log("Python: " + sys.version)
        log("Executable: " + sys.executable)
        log("Script: " + os.path.abspath(__file__))
        log("Debug log: " + LOG_FILE)

        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.OpenGL)
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)

        fmt.setSwapInterval(0)

        QSurfaceFormat.setDefaultFormat(fmt)

        app = QApplication(sys.argv)
        app.setApplicationName("NetBrot")
        app.setStyleSheet(STYLE)

        log("QApplication создан.")

        window = MainWindow()
        log("MainWindow создан.")

        window.debug.set_status("Ожидание initializeGL()...")

        window.show()
        log("Window.show() завершён.")

        return app.exec()

    except Exception:
        error = traceback.format_exc()
        log("FATAL ERROR:\n" + error, logging.ERROR)

        try:
            QMessageBox.critical(None, "NetBrot — критическая ошибка", error)
        except Exception:
            pass

        return 1


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":
    sys.exit(main())