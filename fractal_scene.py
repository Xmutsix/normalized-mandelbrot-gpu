"""Independent scene model and shader generation for coupled complex orbits."""
from dataclasses import dataclass, field
import copy
from node_graph import make_preset, compile_glsl, validate

MAX_OBJECTS = 4
FORMULAS = ('Mandelbrot', 'Julia', 'Кубический', 'Burning Ship', 'Tricorn', 'Граф узлов', 'Риман ζ: поиск нулей')
ZETA_FORMULA = 6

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
    slot: int = -1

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
        item = copy.deepcopy(obj)
        occupied = {o.slot for o in self.objects}
        item.slot = next(i for i in range(MAX_OBJECTS) if i not in occupied)
        self.objects.append(item)

    def duplicate(self, index):
        obj = copy.deepcopy(self.objects[index]); obj.name += ' копия'
        self.add(obj)



def scene_values(scene):
    values = {'scene_coupling': scene.coupling}
    for obj in scene.objects:
        for name in ('x', 'y', 'scale', 'c_x', 'c_y', 'radius', 'softness', 'iterations'):
            values[f'scene_{obj.slot}_{name}'] = getattr(obj, name)
    return values


def apply_scene_values(scene, values):
    """Apply only values belonging to existing slots; never create objects implicitly."""
    scene.coupling = values.get('scene_coupling', scene.coupling)
    for obj in scene.objects:
        for name in ('x', 'y', 'scale', 'c_x', 'c_y', 'radius', 'softness', 'iterations'):
            key = f'scene_{obj.slot}_{name}'
            if key in values: setattr(obj, name, values[key])




def scene_supports_fp64(scene, normalization):
    return normalization in (0, 5) and all(o.formula not in (5, ZETA_FORMULA) for o in scene.objects if o.enabled)


def scene_zeta_source(source):
    """Extend the float scene only; double precision falls back when ζ is visible."""
    replacements = [
        ("    float weights[4]; float escape[4];", """    float weights[4]; float escape[4];
    bool stopped[4]; bool nextStopped[4]; bool failedZ[4]; bool nextFailedZ[4];
    vec3 zColors[4]; vec3 nextColors[4];"""),
        ("        weights[j]=0.0; escape[j]=0.0; escapeRadius[j]=4.0;", """        stopped[j]=false; failedZ[j]=false; zColors[j]=toLinear(vec3(.035,.06,.29));
        weights[j]=0.0; escape[j]=0.0; escapeRadius[j]=4.0;"""),
        ("z[j] = u_scene_formula[j] == 1 ? localPoint : vec2(0.0);", "z[j] = (u_scene_formula[j] == 1 || u_scene_formula[j] == 6) ? localPoint : vec2(0.0);"),
        ("            nextZ[j]=z[j]; nextEscape[j]=escape[j];", """            nextZ[j]=z[j]; nextEscape[j]=escape[j];
            nextStopped[j]=stopped[j]; nextFailedZ[j]=failedZ[j]; nextColors[j]=zColors[j];"""),
        ("weights[j]<=0.0 || step>=u_scene_iterations[j]) continue;", "weights[j]<=0.0 || step>=u_scene_iterations[j] || stopped[j]) continue;"),
        ("if (k != j && weights[k]>0.0 && step<u_scene_iterations[k]) {", "if (k != j && weights[k]>0.0 && step<u_scene_iterations[k] && !failedZ[k]) {"),
        ("others += clamp(z[k],vec2(-4.0),vec2(4.0))*weights[k]; sum+=weights[k];", """float limit = (u_scene_formula[k]==6 || u_scene_formula[j]==6) ? 40.0 : 4.0;
                    others += clamp(z[k],vec2(-limit),vec2(limit))*weights[k]; sum+=weights[k];"""),
        ("            vec2 w=inputZ;", """            if (f==6) {
                vec2 zf;
                if (!zetaApprox(inputZ,zf)) { nextFailedZ[j]=true; nextStopped[j]=true; continue; }
                if (length(zf)<.001) {
                    nextColors[j]=sceneZetaColor(inputZ,step);
                    nextStopped[j]=true; continue;
                }
                vec2 fp,fm;
                if (!zetaApprox(inputZ+vec2(.003,0),fp) || !zetaApprox(inputZ-vec2(.003,0),fm)) {
                    nextFailedZ[j]=true; nextStopped[j]=true; continue;
                }
                vec2 deriv=(fp-fm)/.006;
                if (dot(deriv,deriv)<1e-10) { nextStopped[j]=true; continue; }
                vec2 zr=inputZ-zetaCdiv(zf,deriv);
                if (any(isnan(zr)) || any(isinf(zr))) { nextFailedZ[j]=true; nextStopped[j]=true; continue; }
                if (abs(zr.x)>30.0 || abs(zr.y)>40.0) { nextStopped[j]=true; continue; }
                nextZ[j]=normalizeZ(zr,u_strength);
                continue;
            }
            vec2 w=inputZ;"""),
        ("for (int j=0; j<4; ++j) { z[j]=nextZ[j]; escape[j]=nextEscape[j]; }", """for (int j=0; j<4; ++j) { z[j]=nextZ[j]; escape[j]=nextEscape[j];
            stopped[j]=nextStopped[j]; failedZ[j]=nextFailedZ[j]; zColors[j]=nextColors[j]; }"""),
        ("    float value=0.0; float inside=0.0;", "    float value=0.0; float inside=0.0; float complexWeight=0.0; vec3 zetaColor=vec3(0.0);"),
        ("""        float v;
        float iters""", """        if (u_scene_formula[j]==6) {
            zetaColor+=(failedZ[j] ? vec3(0,1,0) : zColors[j])*weights[j];
            continue;
        }
        complexWeight+=weights[j];
        float v;
        float iters"""),
        ("""    value/=totalWeight;
    vec3 color=paint(value, inside/totalWeight>=u_threshold);""", """    vec3 color=zetaColor/totalWeight;
    if (complexWeight>0.0) color+=paint(value/complexWeight, inside/complexWeight>=u_threshold)*complexWeight/totalWeight;"""),
    ]
    for old, new in replacements:
        if source.count(old) != 1: raise ValueError('Scene zeta shader marker missing: ' + old)
        source=source.replace(old,new,1)
    helper = '''
vec3 sceneZetaColor(vec2 orbit, int steps) {
    const float roots[7]=float[7](14.1347251417347,21.0220396387716,25.0108575801457,
        30.4248761258595,32.9350615877392,37.5861781588257,40.9187190121475);
    const vec3 colors[7]=vec3[7](vec3(.97,.58,.58),vec3(.81,.34,.62),vec3(.62,.27,.80),
        vec3(.93,.55,.73),vec3(.72,.42,.80),vec3(.92,.59,.50),vec3(.63,.34,.71));
    int best=0; float delta=abs(orbit.y-roots[0]);
    for(int r=1;r<7;++r) if(abs(orbit.y-roots[r])<delta) {best=r; delta=abs(orbit.y-roots[r]);}
    if (abs(orbit.x-.5)>=.02 || delta>=.02) return toLinear(vec3(.035,.06,.29));
    vec3 col=colors[best]*(.35+.65*exp(-float(steps)/18.0));
    if (u_palette==1) col=vec3(1.0);
    else if (u_palette==2) col=vec3(dot(col,vec3(.2126,.7152,.0722)));
    return toLinear(col);
}
'''
    return source.replace('void renderScene(vec2 point)', helper+'\nvoid renderScene(vec2 point)', 1)

def scene_glsl(scene, high_precision=False):
    """Fixed number of uniforms; only user graphs are compiled into source."""
    functions = []
    for i in range(MAX_OBJECTS):
        graph = scene.objects[i].graph if i < len(scene.objects) else make_preset('mandelbrot')
        functions.append('vec2 sceneGraph%d(vec2 z, vec2 c) {\n%s\n}' % (i, compile_glsl(graph)))
    source = '''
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
    float escapeRadius[4]; float sums[4]; float changes[4]; float last[4]; float angle[4];
    float totalWeight = 0.0;
    for (int j=0; j<4; ++j) {
        weights[j]=0.0; escape[j]=0.0; escapeRadius[j]=4.0;
        sums[j]=0.0; changes[j]=0.0; last[j]=0.0; angle[j]=0.0;
        z[j]=vec2(0.0); c[j]=vec2(0.0);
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
            if (j>=u_scene_count || weights[j]<=0.0 || step>=u_scene_iterations[j]) continue;
            anyActive=true;
            // Exchange previous-iteration values, not partially updated neighbours.
            vec2 others=vec2(0.0); float sum=0.0;
            for (int k=0; k<4; ++k) {
                if (k != j && weights[k]>0.0 && step<u_scene_iterations[k]) {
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
            result=normalizeZ(clamp(result,vec2(-1e12),vec2(1e12)), u_strength);
            float r=length(result);
            if (r>1e8 || r!=r) { r=1e8; result=vec2(1e8,0.0); }
            if (escape[j]==0.0 && r>4.0) { nextEscape[j]=float(step+1); escapeRadius[j]=r; }
            sums[j]+=r; changes[j]+=abs(r-last[j]); last[j]=r; angle[j]=atan(result.y,result.x);
            nextZ[j]=result;
        }
        for (int j=0; j<4; ++j) { z[j]=nextZ[j]; escape[j]=nextEscape[j]; }
        if (!anyActive) break;
    }
    float value=0.0; float inside=0.0;
    for (int j=0; j<4; ++j) {
        if (weights[j]<=0.0) continue;
        float v;
        float iters=max(float(u_scene_iterations[j]),1.0);
        if (u_color_mode==0) v=1.0-exp(-sums[j]/iters);
        else if (u_color_mode==1) v=1.0-exp(-last[j]);
        else if (u_color_mode==2) v=1.0-exp(-2.0*changes[j]/iters);
        else if (u_color_mode==3) v=(angle[j]+3.14159265)/6.2831853;
        else {
            float power=u_scene_formula[j]==2 ? 3.0 : 2.0;
            float smoothEscape=escape[j]+1.0-log(max(log(max(escapeRadius[j],4.0))/log(4.0),1e-6))/log(power);
            v=escape[j]==0.0 ? 0.0 : 1.0-exp(-max(smoothEscape,0.0)*0.08);
        }
        value+=v*weights[j];
        inside+=(u_color_mode==4 ? (escape[j]==0.0 ? 1.0 : 0.0) : (v>=u_threshold ? 1.0 : 0.0))*weights[j];
    }
    if (totalWeight<=0.0) { writeSample(vec3(0.0)); return; }
    value/=totalWeight;
    vec3 color=paint(value, inside/totalWeight>=u_threshold);
    // Coverage fades to black at local edges rather than cancelling in the average.
    writeSample(color * (u_scene_local ? min(totalWeight,1.0) : 1.0));
}
'''
    if not high_precision:
        return scene_zeta_source(source)
    # Built-in polynomial scene orbits in doubles. Custom node graphs and other
    # normalization modes intentionally stay on the float path.
    body = source[source.index('void renderScene(vec2 point)'):]
    replacements = [
        ('void renderScene(vec2 point)', 'void renderScene64(dvec2 point)'),
        ('vec2 z[4]; vec2 c[4]; vec2 nextZ[4]', 'dvec2 z[4]; dvec2 c[4]; dvec2 nextZ[4]'),
        ('z[j]=vec2(0.0); c[j]=vec2(0.0)', 'z[j]=dvec2(0.0); c[j]=dvec2(0.0)'),
        ('vec2 localPoint = (point-u_scene_pos[j])/max(u_scene_scale[j], 1e-6);',
         'dvec2 pos=dvec2(u_scene_pos[j])+dvec2(u_scene_pos_low[j]);\n        dvec2 localPoint=(point-pos)/double(max(u_scene_scale[j],1e-6));'),
        ('u_scene_formula[j] == 1 ? u_scene_c[j] : localPoint',
         'u_scene_formula[j] == 1 ? dvec2(u_scene_c[j])+dvec2(u_scene_c_low[j]) : localPoint'),
        ('u_scene_formula[j] == 1 ? localPoint : vec2(0.0)', 'u_scene_formula[j] == 1 ? localPoint : dvec2(0.0)'),
        ('float dist = length(point-u_scene_pos[j]);', 'float dist = float(length(point-pos));'),
        ('vec2 others=vec2(0.0);', 'dvec2 others=dvec2(0.0);'),
        ('clamp(z[k],vec2(-4.0),vec2(4.0))*weights[k]', 'clamp(z[k],dvec2(-4.0),dvec2(4.0))*double(weights[k])'),
        ('vec2 inputZ = sum>0.0 ? mix(z[j], others/sum, u_scene_coupling * min(sum,1.0)) : z[j];',
         'dvec2 inputZ = sum>0.0 ? mix(z[j], others/double(sum), double(u_scene_coupling * min(sum,1.0))) : z[j];'),
        ('clamp(inputZ,vec2(-1e6),vec2(1e6))', 'clamp(inputZ,dvec2(-1e6),dvec2(1e6))'),
        ('vec2 w=inputZ;', 'dvec2 w=inputZ;'),
        ('vec2 sq=cmul(w,w);', 'dvec2 sq=sceneDmul(w,w);'),
        ('vec2 result = f==5 ? sceneGraph(j,inputZ,c[j]) : (f==2 ? cmul(sq,w) : sq)+c[j];',
         'dvec2 result = (f==2 ? sceneDmul(sq,w) : sq)+c[j];'),
        ('result=normalizeZ(clamp(result,vec2(-1e12),vec2(1e12)), u_strength);',
         'result=sceneDnormalize(clamp(result,dvec2(-1e12),dvec2(1e12)));'),
        ('float r=length(result);', 'float r=float(length(result));'),
        ('result=vec2(1e8,0.0);', 'result=dvec2(1e8,0.0);'),
        ('angle[j]=atan(result.y,result.x);', 'angle[j]=atan(float(result.y),float(result.x));'),
    ]
    for old, new in replacements:
        if old not in body: raise ValueError('Scene FP64 shader marker missing: ' + old)
        body = body.replace(old, new)
    return scene_zeta_source(source) + '''
uniform vec2 u_scene_pos_low[4];
uniform vec2 u_scene_c_low[4];
uniform bool u_scene_fp64_eligible;
dvec2 sceneDmul(dvec2 a, dvec2 b) { return dvec2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x); }
dvec2 sceneDnormalize(dvec2 z) {
    if (u_normalization==5) return z;
    double r=length(z);
    if (r<1e-12) return z;
    double nr=r/(1.0+r);
    double finalR=r+(nr-r)*double(u_strength);
    if (!u_allow_reflection) finalR=max(finalR,0.0);
    return z/r*clamp(finalR,-1e6,1e6);
}
''' + body
