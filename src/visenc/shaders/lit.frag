#version 330
in vec3 fragPosition; in vec2 fragTexCoord; in vec4 fragColor; in vec3 fragNormal;
uniform sampler2D texture0; uniform vec4 colDiffuse;
uniform sampler2D detailA; uniform sampler2D normalA;
uniform sampler2D detailB; uniform sampler2D normalB;
uniform sampler2D detailC; uniform sampler2D normalC;
uniform sampler2D shadowMap;
uniform int classMode; uniform float detailStrength; uniform vec3 photoColour;
uniform vec3 tileSize; uniform vec3 meanA; uniform vec3 meanB; uniform vec3 meanC;
#ifdef PRESENTATION_LIGHT
uniform vec3 tileHeight;
#endif
uniform mat4 lightVP; uniform float shadowTexel; uniform float shadowBias;
uniform vec3 viewPos; uniform vec3 sunDir; uniform vec3 sunColor;
uniform vec3 skyAmbient; uniform vec3 groundAmbient; uniform vec3 tint;
uniform vec3 fogColor; uniform float fogDensity; uniform float exposure;
out vec4 finalColor;

vec3 linear_rgb(vec3 c) {
    return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThanEqual(c, vec3(0.04045)));
}
vec3 display_rgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, 12.92 * c, lessThanEqual(c, vec3(0.0031308)));
}

vec3 triWeights(vec3 n) { vec3 w = pow(abs(n), vec3(4.0)); return w / (w.x + w.y + w.z); }
vec3 triSample(sampler2D t, vec3 p, vec3 w, vec2 s) {
#ifdef PRESENTATION_LIGHT
    return linear_rgb(texture(t, p.zy / s).rgb) * w.x
         + linear_rgb(texture(t, p.xz / s).rgb) * w.y
         + linear_rgb(texture(t, p.xy / s).rgb) * w.z;
#else
    return texture(t, p.zy / s).rgb * w.x + texture(t, p.xz / s).rgb * w.y + texture(t, p.xy / s).rgb * w.z;
#endif
}
// Whiteout-blended triplanar normal mapping (tangent spaces aligned with the projection axes).
vec3 triNormal(sampler2D t, vec3 p, vec3 n, vec3 w, vec2 s) {
    vec3 tx = texture(t, p.zy / s).xyz * 2.0 - 1.0;
    vec3 ty = texture(t, p.xz / s).xyz * 2.0 - 1.0;
    vec3 tz = texture(t, p.xy / s).xyz * 2.0 - 1.0;
    tx = vec3(tx.xy + n.zy, abs(tx.z) * n.x);
    ty = vec3(ty.xy + n.xz, abs(ty.z) * n.y);
    tz = vec3(tz.xy + n.xy, abs(tz.z) * n.z);
    return normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

void main() {
    vec3 palette = (texture(texture0, fragTexCoord) * colDiffuse).rgb;
#ifdef PRESENTATION_LIGHT
    palette = linear_rgb(texture(texture0, fragTexCoord).rgb) * colDiffuse.rgb;
#endif
    vec3 n = normalize(fragNormal);
    if (!gl_FrontFacing) n = -n;
    vec3 geomN = n;
    vec3 albedo = palette;
    if (classMode != 0) {
        vec3 p = fragPosition, w = triWeights(n);
        float variant = fragColor.r, kind = floor(fragColor.g * 4.0 + 0.5);
        vec2 sA = vec2(tileSize.x), sB = vec2(tileSize.y), sC = vec2(tileSize.z);
#ifdef PRESENTATION_LIGHT
        sA.y = tileHeight.x; sB.y = tileHeight.y; sC.y = tileHeight.z;
#endif
        vec3 dA = triSample(detailA, p, w, sA), dB = triSample(detailB, p, w, sB), dC = triSample(detailC, p, w, sC);
        vec3 nA = triNormal(normalA, p, n, w, sA), nB = triNormal(normalB, p, n, w, sB), nC = triNormal(normalC, p, n, w, sC);
        vec3 sel;
        if (classMode == 1) {          // ground: two grasses blended at large scale, dirt patches
            float m = vnoise(p.xz / 35.0), d = smoothstep(0.62, 0.75, vnoise(p.xz / 18.0 + 7.3));
            sel = vec3((1.0 - d) * (1.0 - m), (1.0 - d) * m, d);
        } else if (classMode == 2) {   // road: pavement tiles, else one of two asphalts
            sel = kind > 2.5 ? vec3(0, 1, 0) : (variant < 0.5 ? vec3(1, 0, 0) : vec3(0, 0, 1));
        } else if (classMode == 3) {   // building: roofs, else one of two walls
            sel = n.y > 0.7 ? vec3(0, 0, 1) : (variant < 0.5 ? vec3(1, 0, 0) : vec3(0, 1, 0));
        } else if (classMode == 4) {   // vegetation: bark, else one of two foliages
            sel = kind > 1.5 ? vec3(0, 0, 1) : (variant < 0.5 ? vec3(1, 0, 0) : vec3(0, 1, 0));
        } else {                       // props
            sel = variant < 0.5 ? vec3(1, 0, 0) : vec3(0, 1, 0);
        }
        // Slots flagged in photoColour take the texture's own colour (roofs, dirt, bark); the rest
        // keep a base hue and gain only the texture's pattern (Poly Haven grass/leaf photos are dry
        // brown, and Kenney palettes carry window/trim detail worth keeping).
        vec3 base = palette;
        if (classMode == 1) base = mix(vec3(0.22, 0.36, 0.13), vec3(0.34, 0.44, 0.17), vnoise(p.xz / 60.0));
        if (classMode == 4) base = mix(vec3(0.17, 0.30, 0.10), vec3(0.33, 0.42, 0.14), variant);
#ifdef PRESENTATION_LIGHT
        if (classMode == 1 || classMode == 4) base = linear_rgb(base);
#endif
        vec3 cA = mix(base * mix(vec3(1.0), dA / max(meanA, vec3(0.02)), detailStrength), dA, photoColour.x);
        vec3 cB = mix(base * mix(vec3(1.0), dB / max(meanB, vec3(0.02)), detailStrength), dB, photoColour.y);
        vec3 cC = mix(base * mix(vec3(1.0), dC / max(meanC, vec3(0.02)), detailStrength), dC, photoColour.z);
        // Roofs share one texture per view; per-building brightness and warmth keep them from looking cloned.
        if (classMode == 3) cC *= mix(vec3(0.7, 0.72, 0.78), vec3(1.25, 1.15, 1.0), fract(variant * 7.31));
        albedo = cA * sel.x + cB * sel.y + cC * sel.z;
        n = normalize(nA * sel.x + nB * sel.y + nC * sel.z);
    }
#ifdef PRESENTATION_LIGHT
        // Preserve the faceted mesh silhouette and keep normal detail from dominating the light.
        n = normalize(mix(geomN, n, 0.55));
#endif
    float ndl = max(dot(n, sunDir), 0.0);
    float lit = 1.0;
    vec4 ls = lightVP * vec4(fragPosition, 1.0);
    vec3 sc = ls.xyz / ls.w * 0.5 + 0.5;
    if (all(greaterThan(sc, vec3(0.0))) && all(lessThan(sc, vec3(1.0)))) {
        float bias = shadowBias * (1.0 + 3.0 * (1.0 - max(dot(geomN, sunDir), 0.0)));
        float occ = 0.0;
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++)
                occ += (sc.z - bias > texture(shadowMap, sc.xy + vec2(i, j) * shadowTexel).r) ? 1.0 : 0.0;
        lit = 1.0 - occ / 9.0;
    }
    vec3 ambient = mix(groundAmbient, skyAmbient, 0.5 + 0.5 * n.y);
    vec3 h = normalize(normalize(viewPos - fragPosition) + sunDir);
    float spec = pow(max(dot(n, h), 0.0), 48.0) * 0.12 * step(0.0, dot(geomN, sunDir));
#ifdef PRESENTATION_LIGHT
    float facing = max(dot(geomN, sunDir), 0.0);
    // Normal maps should not light the back of a surface. Matte surfaces get a small, broad highlight.
    ndl *= smoothstep(0.0, 0.16, facing);
    spec = pow(max(dot(n, h), 0.0), 32.0) * 0.035 * ndl;
    vec3 c = (albedo * tint * (ambient + sunColor * ndl * lit) + sunColor * spec * lit) * exposure;
    float luminance = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c /= 1.0 + 0.28 * luminance;
    c = mix(linear_rgb(fogColor), c, exp(-fogDensity * length(fragPosition - viewPos)));
    finalColor = vec4(display_rgb(c), 1.0);
#else
    vec3 c = (albedo * tint * (ambient + sunColor * ndl * lit) + sunColor * spec * lit) * exposure;
    c = mix(fogColor, c, exp(-fogDensity * length(fragPosition - viewPos)));
    finalColor = vec4(clamp(c, 0.0, 1.0), 1.0);
#endif
}
