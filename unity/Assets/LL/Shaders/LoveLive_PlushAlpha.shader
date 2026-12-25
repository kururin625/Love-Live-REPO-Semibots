// See-through nesoberi pieces (tulle, sheer ribbons): the game draws them with NesoberiCharaAlpha or
// Particles/Alpha Blended, double-sided, colour 2 x _TintColor x texture, alpha 2 x _TintColor.a x texture alpha.
// Same felt lighting as LoveLive/Plush, blended over what is behind; casts no shadow.
Shader "LoveLive/PlushAlpha" {
  Properties {
    _MainTex ("Texture", 2D) = "white" {}
    _TintColor ("Tint (x2)", Color) = (0.5, 0.5, 0.5, 0.35)
    _ShadowColor ("Shadow Tint", Color) = (0.9, 0.31, 0.31, 1)
    _ShadowStrength ("Shadow Tint Strength", Range(0,1)) = 0.35
    _RimColor ("Rim Color", Color) = (0.48, 0.69, 0.78, 1)
    _RimStrength ("Rim Strength", Range(0,1)) = 0.25
    _MinBrightness ("Minimum Brightness", Range(0,1)) = 0.12
  }
  SubShader {
    Tags { "RenderType"="Transparent" "Queue"="Transparent" "IgnoreProjector"="True" }
    Cull Off
    ZWrite Off
    Pass {
      Tags { "LightMode"="ForwardBase" }
      Blend SrcAlpha OneMinusSrcAlpha
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #pragma multi_compile_fwdbase
      #include "UnityCG.cginc"
      #include "Lighting.cginc"
      sampler2D _MainTex; float4 _MainTex_ST;
      fixed4 _TintColor, _ShadowColor, _RimColor;
      half _ShadowStrength, _RimStrength, _MinBrightness;
      struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; float3 n : TEXCOORD1; float3 wp : TEXCOORD2; half3 sh : TEXCOORD3; half3 shb : TEXCOORD4; };
      half3 VertLights (float3 wp, float3 n) {
        half3 s = ShadeSH9(half4(n, 1));
        #ifdef VERTEXLIGHT_ON
        s += Shade4PointLights(unity_4LightPosX0, unity_4LightPosY0, unity_4LightPosZ0,
            unity_LightColor[0].rgb, unity_LightColor[1].rgb, unity_LightColor[2].rgb, unity_LightColor[3].rgb,
            unity_4LightAtten0, wp, n);
        #endif
        return s;
      }
      v2f vert (appdata_base v) {
        v2f o; o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.texcoord, _MainTex);
        o.n = UnityObjectToWorldNormal(v.normal); o.wp = mul(unity_ObjectToWorld, v.vertex).xyz;
        o.sh = VertLights(o.wp, o.n); o.shb = VertLights(o.wp, -o.n);
        return o;
      }
      fixed4 frag (v2f i, float facing : VFACE) : SV_Target {
        fixed4 c = tex2D(_MainTex, i.uv);
        float3 n = normalize(i.n) * (facing > 0 ? 1 : -1);
        half3 sh = facing > 0 ? i.sh : i.shb;
        float3 l = normalize(_WorldSpaceLightPos0.xyz);
        float3 vdir = normalize(_WorldSpaceCameraPos - i.wp);
        half lit = saturate(dot(n, l) * 0.5 + 0.5);
        half3 tint = lerp(half3(1,1,1), _ShadowColor.rgb, _ShadowStrength * (1 - lit));
        half3 light = _LightColor0.rgb * lit + sh;
        light /= max(1.0, max(light.r, max(light.g, light.b)));
        half3 col = saturate(2.0 * _TintColor.rgb * c.rgb) * tint * max(light, _MinBrightness);
        half rim = pow(1 - saturate(dot(n, vdir)), 3) * _RimStrength;
        col += _RimColor.rgb * rim * saturate(Luminance(light) + 0.2);
        return fixed4(min(col, 1.0), saturate(2.0 * _TintColor.a * c.a));
      }
      ENDCG
    }
    Pass {
      Tags { "LightMode"="ForwardAdd" }
      Blend SrcAlpha One
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #pragma multi_compile_fwdadd
      #include "UnityCG.cginc"
      #include "Lighting.cginc"
      #include "AutoLight.cginc"
      sampler2D _MainTex; float4 _MainTex_ST; fixed4 _TintColor;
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
        half hl = saturate(dot(n, l) * 0.5 + 0.5); hl *= hl;
        half3 lc = _LightColor0.rgb * hl * LIGHT_ATTENUATION(i);
        lc /= max(1.0, max(lc.r, max(lc.g, lc.b)));
        return fixed4(saturate(2.0 * _TintColor.rgb * c.rgb) * lc, saturate(2.0 * _TintColor.a * c.a));
      }
      ENDCG
    }
  }
}
