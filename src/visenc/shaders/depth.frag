#version 330
// Optical-Z depth packed into 24 bits of RGB: value = depth / far * (2^24 - 1).
in vec3 fragPosition; in vec2 fragTexCoord; in vec4 fragColor; in vec3 fragNormal;
uniform vec3 viewPos; uniform vec3 camForward; uniform float far;
out vec4 finalColor;
void main() {
    float v = floor(clamp(dot(fragPosition - viewPos, camForward) / far, 0.0, 1.0) * 16777215.0);
    float r = floor(v / 65536.0);
    float g = floor((v - r * 65536.0) / 256.0);
    float b = v - r * 65536.0 - g * 256.0;
    finalColor = vec4(r, g, b, 255.0) / 255.0;
}
