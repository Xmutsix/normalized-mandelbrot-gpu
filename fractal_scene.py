"""Independent scene model and shader generation for coupled complex orbits."""
from dataclasses import dataclass, field
import copy
from node_graph import make_preset, compile_glsl, validate

MAX_OBJECTS = 4
FORMULAS = ('Mandelbrot', 'Julia', 'Кубический', 'Burning Ship', 'Tricorn', 'Граф узлов')

@dataclass
class SceneObject:
    name: str = 'Mandelbrot'
    formula: int = 0
    x: float = 0.0
    y: float = 0.0
    scale: float = 1.0
    iterations: int = 100
    c_x: float = -0.8
    c_y: float = 0.156
    radius: float = 2.0
    softness: float = 0.5
    enabled: bool = True
    graph: dict = field(default_factory=lambda: make_preset('mandelbrot'))

@dataclass
class FractalScene:
    enabled: bool = False
    local: bool = False
    coupling: float = 0.25
    objects: list = field(default_factory=list)

    def add(self, obj):
        if len(self.objects) >= MAX_OBJECTS:
            raise ValueError(f'Не более {MAX_OBJECTS} объектов в сцене.')
        validate(obj.graph)
        self.objects.append(copy.deepcopy(obj))

    def duplicate(self, index):
        obj = copy.deepcopy(self.objects[index]); obj.name += ' копия'
        self.add(obj)


def scene_glsl(scene):
    """Fixed number of uniforms; only user graphs are compiled into source."""
    functions = []
    for i in range(MAX_OBJECTS):
        graph = scene.objects[i].graph if i < len(scene.objects) else make_preset('mandelbrot')
        functions.append('vec2 sceneGraph%d(vec2 z, vec2 c) {\n%s\n}' % (i, compile_glsl(graph)))
    return '''
uniform bool u_scene_enabled;
uniform bool u_scene_local;
uniform float u_scene_coupling;
uniform int u_scene_count;
uniform int u_scene_formula[4];
uniform int u_scene_iterations[4];
uniform int u_scene_visible[4];
uniform vec2 u_scene_pos[4];
uniform vec2 u_scene_c[4];
uniform float u_scene_scale[4];
uniform float u_scene_radius[4];
uniform float u_scene_softness[4];
''' + '\n'.join(functions) + '''
vec2 sceneGraph(int i, vec2 z, vec2 c) {
    if (i == 0) return sceneGraph0(z,c);
    if (i == 1) return sceneGraph1(z,c);
    if (i == 2) return sceneGraph2(z,c);
    return sceneGraph3(z,c);
}
void renderScene(vec2 point) {
    vec2 z[4]; vec2 c[4]; vec2 nextZ[4]; float nextEscape[4];
    float weights[4]; float escape[4];
    float totalWeight = 0.0;
    for (int j=0; j<4; ++j) {
        weights[j]=0.0; escape[j]=0.0; z[j]=vec2(0.0); c[j]=vec2(0.0);
        if (j >= u_scene_count || u_scene_visible[j] == 0) continue;
        vec2 localPoint = (point-u_scene_pos[j])/max(u_scene_scale[j], 1e-6);
        c[j] = u_scene_formula[j] == 1 ? u_scene_c[j] : localPoint;
        z[j] = u_scene_formula[j] == 1 ? localPoint : vec2(0.0);
        float dist = length(point-u_scene_pos[j]);
        float outer = u_scene_radius[j];
        float inner = outer * (1.0-u_scene_softness[j]);
        weights[j] = u_scene_local ? 1.0-smoothstep(inner, max(inner+1e-6, outer), dist) : 1.0;
        totalWeight += weights[j];
    }
    for (int step=0; step<2048; ++step) {
        bool anyActive=false;
        for (int j=0; j<4; ++j) {
            nextZ[j]=z[j]; nextEscape[j]=escape[j];
            if (j>=u_scene_count || weights[j]<=0.0 || step>=u_scene_iterations[j] || escape[j]>0.0) continue;
            anyActive=true;
            // Exchange previous-iteration values, not partially updated neighbours.
            vec2 others=vec2(0.0); float sum=0.0;
            for (int k=0; k<4; ++k) {
                if (k != j && weights[k]>0.0 && escape[k]==0.0 && step<u_scene_iterations[k]) {
                    others += clamp(z[k],vec2(-4.0),vec2(4.0))*weights[k]; sum+=weights[k];
                }
            }
            vec2 inputZ = sum>0.0 ? mix(z[j], others/sum, u_scene_coupling * min(sum,1.0)) : z[j];
            inputZ=clamp(inputZ,vec2(-1e6),vec2(1e6));
            int f=u_scene_formula[j];
            vec2 w=inputZ;
            if (f==3) w=abs(w);
            if (f==4) w.y=-w.y;
            vec2 sq=cmul(w,w);
            vec2 result = f==5 ? sceneGraph(j,inputZ,c[j]) : (f==2 ? cmul(sq,w) : sq)+c[j];
            result=clamp(result,vec2(-1e12),vec2(1e12));
            if (length(result)>4.0) nextEscape[j]=float(step+1);
            nextZ[j]=result;
        }
        for (int j=0; j<4; ++j) { z[j]=nextZ[j]; escape[j]=nextEscape[j]; }
        if (!anyActive) break;
    }
    float value=0.0; float inside=0.0;
    for (int j=0; j<4; ++j) {
        if (weights[j]<=0.0) continue;
        float v=escape[j]==0.0 ? 0.0 : 1.0-exp(-escape[j]*0.08);
        value+=v*weights[j]; inside+=(escape[j]==0.0 ? 1.0 : 0.0)*weights[j];
    }
    if (totalWeight<=0.0) { writeSample(vec3(0.0)); return; }
    value/=totalWeight;
    vec3 color=paint(value, inside/totalWeight>=u_threshold);
    // Coverage fades to black at local edges rather than cancelling in the average.
    writeSample(color * (u_scene_local ? min(totalWeight,1.0) : 1.0));
}
'''
