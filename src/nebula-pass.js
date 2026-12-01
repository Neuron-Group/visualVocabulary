// Screen-space raymarch through the star-derived 3D nebula. The volume is
// rendered at reduced resolution (the glow is low-frequency) and composited
// additively before bloom, so the nebula participates in the final lighting.
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import {
  GLSL3, HalfFloatType, LinearFilter, Matrix4, RawShaderMaterial, ShaderMaterial,
  Vector3, WebGLRenderTarget
} from 'three';

const VERTEX = `
precision highp float;
in vec3 position;
in vec2 uv;
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const FRAGMENT = `
precision highp float;
precision highp sampler3D;
in vec2 vUv;
out vec4 outColor;

uniform sampler3D uVolume;
uniform vec3 uCameraPos;
uniform mat4 uInvProjection;
uniform mat4 uCameraWorld;
uniform float uRadius;
uniform float uIntensity;
uniform float uLuminosity;
uniform int uSteps;

float hash12(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec4 eye = uInvProjection * vec4(ndc, 0.0, 1.0);
  eye /= eye.w;
  vec3 dir = normalize(mat3(uCameraWorld) * normalize(eye.xyz));
  vec3 ro = uCameraPos;

  vec3 invDir = 1.0 / (dir + vec3(1e-7));
  vec3 t0 = (-uRadius - ro) * invDir;
  vec3 t1 = ( uRadius - ro) * invDir;
  vec3 tmin = min(t0, t1);
  vec3 tmax = max(t0, t1);
  float tNear = max(max(tmin.x, tmin.y), tmin.z);
  float tFar = min(min(tmax.x, tmax.y), tmax.z);
  if (tFar <= max(tNear, 0.0)) {
    outColor = vec4(0.0);
    return;
  }
  tNear = max(tNear, 0.0);
  float stepLen = (tFar - tNear) / float(uSteps);
  float jitter = hash12(gl_FragCoord.xy);
  vec3 acc = vec3(0.0);
  float wsum = 0.0;

  for (int i = 0; i < 32; i++) {
    if (i >= uSteps) break;
    float t = tNear + (float(i) + jitter) * stepLen;
    vec3 p = ro + dir * t;
    vec3 uvw = (p + vec3(uRadius)) / (2.0 * uRadius);
    vec4 star = texture(uVolume, uvw);
    float edge = smoothstep(1.0, 0.78, length(p) / uRadius);
    float density = star.a * edge;
    // The texture is authored in sRGB; accumulate in linear space.
    vec3 col = pow(star.rgb, vec3(2.2));
    // Luminosity lifts the colour's mid-tones non-linearly; this is distinct
    // from the density/brightness control.
    col = pow(max(col, vec3(0.0)), vec3(1.0 / max(0.04, uLuminosity)));
    acc += col * density;
    wsum += density;
  }

  acc /= max(1.0, float(uSteps));
  // Keep the volume subtle but present; bloom turns this low-res emission into
  // a soft light field around the cloud.
  acc *= uIntensity;
  outColor = vec4(acc, 1.0);
}
`;

const COMPOSITE_VERTEX = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const COMPOSITE_FRAGMENT = `
uniform sampler2D tScene;
uniform sampler2D tVolume;
varying vec2 vUv;
void main() {
  vec3 scene = texture2D(tScene, vUv).rgb;
  vec3 volume = texture2D(tVolume, vUv).rgb;
  gl_FragColor = vec4(scene + volume, 1.0);
}
`;

export class VolumetricNebulaPass extends Pass {
  constructor({ camera, volume, radius, isMobile = false, intensity = 1.3, luminosity = 0.4 }) {
    super();
    this.camera = camera;
    this.radius = radius;
    this.isMobile = isMobile;
    this.needsSwap = true;
    this.scale = isMobile ? 0.28 : 0.38;
    this.steps = isMobile ? 14 : 22;
    this.intensity = intensity;
    this.luminosity = luminosity;
    this.focus = false;
    this.volume = volume;

    this.rt = new WebGLRenderTarget(1, 1, {
      type: HalfFloatType,
      depthBuffer: false,
      stencilBuffer: false,
      minFilter: LinearFilter,
      magFilter: LinearFilter
    });
    this.rt.texture.generateMipmaps = false;

    this.volumeMaterial = new RawShaderMaterial({
      glslVersion: GLSL3,
      toneMapped: false,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uVolume: { value: volume },
        uCameraPos: { value: new Vector3() },
        uInvProjection: { value: new Matrix4() },
        uCameraWorld: { value: new Matrix4() },
        uRadius: { value: radius },
        uIntensity: { value: intensity },
        uLuminosity: { value: luminosity },
        uSteps: { value: this.steps }
      },
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT
    });

    this.compositeMaterial = new ShaderMaterial({
      toneMapped: false,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        tScene: { value: null },
        tVolume: { value: this.rt.texture }
      },
      vertexShader: COMPOSITE_VERTEX,
      fragmentShader: COMPOSITE_FRAGMENT
    });

    this.quad = new FullScreenQuad(this.volumeMaterial);
  }

  setSize(width, height) {
    const w = Math.max(1, Math.floor(width * this.scale));
    const h = Math.max(1, Math.floor(height * this.scale));
    this.rt.setSize(w, h);
  }

  setVolume(texture) {
    this.volume = texture;
    this.volumeMaterial.uniforms.uVolume.value = texture;
  }

  render(renderer, writeBuffer, readBuffer) {
    const camera = this.camera;
    camera.updateMatrixWorld();
    const uniforms = this.volumeMaterial.uniforms;
    uniforms.uCameraPos.value.copy(camera.position);
    uniforms.uInvProjection.value.copy(camera.projectionMatrixInverse);
    uniforms.uCameraWorld.value.copy(camera.matrixWorld);
    uniforms.uSteps.value = this.steps;
    uniforms.uIntensity.value = this.intensity * (this.focus ? 0.39 : 1.0);
    uniforms.uLuminosity.value = this.luminosity;
    uniforms.uRadius.value = this.radius;

    const autoClear = renderer.autoClear;
    renderer.autoClear = false;

    renderer.setRenderTarget(this.rt);
    this.quad.material = this.volumeMaterial;
    this.quad.render(renderer);

    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.compositeMaterial.uniforms.tScene.value = readBuffer.texture;
    this.compositeMaterial.uniforms.tVolume.value = this.rt.texture;
    this.quad.material = this.compositeMaterial;
    this.quad.render(renderer);

    renderer.autoClear = autoClear;
  }

  dispose() {
    this.rt.dispose();
    this.volumeMaterial.dispose();
    this.compositeMaterial.dispose();
    this.quad.dispose();
  }
}
