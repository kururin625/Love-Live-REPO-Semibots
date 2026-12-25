// Felt plush (Puchiguru nesoberi chibi form). Our own shader, compiled by the editor.
// Double-sided like the game's own NesoberiCharaBody/Face (Cull Off): skirts, frills and ribbons are single
// surfaces, and with back faces culled they showed only as thin slivers from behind.
Shader "LoveLive/Plush" {
  Properties {
    _MainTex ("Texture", 2D) = "white" {}
    _ShadowColor ("Shadow Tint", Color) = (0.9, 0.31, 0.31, 1)
    _ShadowStrength ("Shadow Tint Strength", Range(0,1)) = 0.35
    _RimColor ("Rim Color", Color) = (0.48, 0.69, 0.78, 1)
    _RimStrength ("Rim Strength", Range(0,1)) = 0.25
    _MinBrightness ("Minimum Brightness", Range(0,1)) = 0.12
    _BrightnessClamp ("Max Brightness", Range(0,2)) = 1.0
  }
  SubShader {
    Tags { "RenderType"="Opaque" "Queue"="Geometry" }
    Cull Off
    Pass {
      Tags { "LightMode"="ForwardBase" }
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #pragma multi_compile_fwdbase
      #include "UnityCG.cginc"
      #include "Lighting.cginc"
      #include "AutoLight.cginc"
      sampler2D _MainTex; float4 _MainTex_ST;
      fixed4 _ShadowColor, _RimColor;
      half _ShadowStrength, _RimStrength, _MinBrightness, _BrightnessClamp;
      struct v2f {
        float4 pos : SV_POSITION; float2 uv : TEXCOORD0; float3 n : TEXCOORD1; float3 wp : TEXCOORD2;
        half3 sh : TEXCOORD3; half3 shb : TEXCOORD5; SHADOW_COORDS(4)
      };
      half3 VertLights (float3 wp, float3 n) {
        half3 s = ShadeSH9(half4(n, 1));
        #ifdef VERTEXLIGHT_ON
        // the level's lamps past the pixel-light budget come as 4 per-vertex lights: without these the map's lighting
        // would not reach the plush
        s += Shade4PointLights(unity_4LightPosX0, unity_4LightPosY0, unity_4LightPosZ0,
            unity_LightColor[0].rgb, unity_LightColor[1].rgb, unity_LightColor[2].rgb, unity_LightColor[3].rgb,
            unity_4LightAtten0, wp, n);
        #endif
        return s;
      }
      v2f vert (appdata_base v) {
        v2f o; o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.texcoord, _MainTex);
        o.n = UnityObjectToWorldNormal(v.normal); o.wp = mul(unity_ObjectToWorld, v.vertex).xyz;
        o.sh = VertLights(o.wp, o.n);
        o.shb = VertLights(o.wp, -o.n);     // the back side of a single-surface piece
        TRANSFER_SHADOW(o); return o;
      }
      fixed4 frag (v2f i, float facing : VFACE) : SV_Target {
        fixed4 c = tex2D(_MainTex, i.uv);
        float3 n = normalize(i.n) * (facing > 0 ? 1 : -1);
        half3 sh = facing > 0 ? i.sh : i.shb;
        float3 l = normalize(_WorldSpaceLightPos0.xyz);
        float3 vdir = normalize(_WorldSpaceCameraPos - i.wp);
        half hl = saturate(dot(n, l) * 0.5 + 0.5);                       // soft felt falloff
        half atten = SHADOW_ATTENUATION(i);
        half lit = hl * atten;
        half3 tint = lerp(half3(1,1,1), _ShadowColor.rgb, _ShadowStrength * (1 - lit));
        half3 light = _LightColor0.rgb * lit + sh;
        light /= max(1.0, max(light.r, max(light.g, light.b)));     // never brighter than the texture: keeps the hue
        half3 col = c.rgb * tint * max(light, _MinBrightness);
        half rim = pow(1 - saturate(dot(n, vdir)), 3) * _RimStrength;
        col += _RimColor.rgb * rim * saturate(Luminance(light) + 0.2);
        return fixed4(min(col, _BrightnessClamp), 1);
      }
      ENDCG
    }
    Pass {
      Tags { "LightMode"="ForwardAdd" }
      Blend One One ZWrite Off
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #pragma multi_compile_fwdadd_fullshadows
      #include "UnityCG.cginc"
      #include "Lighting.cginc"
      #include "AutoLight.cginc"
      sampler2D _MainTex; float4 _MainTex_ST;
      struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; float3 n : TEXCOORD1; float3 wp : TEXCOORD2; LIGHTING_COORDS(3,4) };
      v2f vert (appdata_base v) {
        v2f o; o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.texcoord, _MainTex);
        o.n = UnityObjectToWorldNormal(v.normal); o.wp = mul(unity_ObjectToWorld, v.vertex).xyz;
        TRANSFER_VERTEX_TO_FRAGMENT(o); return o;
      }
      fixed4 frag (v2f i, float facing : VFACE) : SV_Target {
        fixed4 c = tex2D(_MainTex, i.uv);
        float3 n = normalize(i.n) * (facing > 0 ? 1 : -1);
        float3 l = normalize(UnityWorldSpaceLightDir(i.wp));
        half hl = saturate(dot(n, l) * 0.5 + 0.5); hl *= hl;           // wrapped, darker toward the back
        half3 lc = _LightColor0.rgb * hl * LIGHT_ATTENUATION(i);
        lc /= max(1.0, max(lc.r, max(lc.g, lc.b)));
        return fixed4(c.rgb * lc, 0);   // the level's lamps and flashlights, at full strength like on the rest of the map
      }
      ENDCG
    }
    Pass {
      Tags { "LightMode"="ShadowCaster" }
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #pragma multi_compile_shadowcaster
      #include "UnityCG.cginc"
      struct v2f { V2F_SHADOW_CASTER; };
      v2f vert (appdata_base v) { v2f o; TRANSFER_SHADOW_CASTER_NORMALOFFSET(o) return o; }
      float4 frag (v2f i) : SV_Target { SHADOW_CASTER_FRAGMENT(i) }
      ENDCG
    }
  }
}
