#version 330
in vec3 fragPosition; in vec2 fragTexCoord; in vec4 fragColor; in vec3 fragNormal;
uniform vec4 classColor;
out vec4 finalColor;
void main() { finalColor = classColor; }
