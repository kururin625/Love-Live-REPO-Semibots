// Builds the Love Live idol prefabs and the asset bundle from the files tools/convert.py wrote to <project>/Import.
// Batch entry points: LLImport.BuildAll (import everything + bundle), LLImport.BundleOnly.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class LLImport
{
    const string Root = "Assets/LL";
    public const string BundleName = "lovelivesemibots";

    // chibi (Smol): baked by tools/chibify.py into model.bin's chibi block (Nendoroid proportions): own mesh,
    // own skeleton at the chibi joint positions, no bone scale. Without that block: the old fallback
    // (same mesh, head bone scaled).
    // The idols have no chibi form any more (dropped 2026-12-20): the prefabs carry no Smol object, and the plugin
    // shows the vanilla robot while crawling, tumbling or dead (CustomModelSwapMod.ChibiForm).
    const bool ChibiForm = false;
    const float SmolScale = 0.30f;      // fallback only
    const float SmolHeadScale = 2.1f;   // fallback only
    const float SmolLift = 0.16f;       // tumble offset, as in the base mod

    static readonly string[] BaseClips = {
        "Stand", "Crouched", "anm_min_eve_chr1052_00_idle01_loop", "StandToCrouch", "CrouchToStand", "ToSmall", "ToBig",
        "StandMove", "CrouchMove", "CrawlMove", "Sprint", "Slide", "Jump", "Fall", "Land", "StandTurn", "Tumble",
        "TumbleIntro", "anm_eve_chr1052_00_idle01_loop" };
    static readonly string[] DeathClips = { "Tumble", "Jump", "Fall" };

    static string ProjectDir => Directory.GetParent(Application.dataPath).FullName;
    static string ImportDir => Path.Combine(ProjectDir, "Import");

    class Bone { public string name, human; public int parent; public Vector3 pos; }
    class Sub { public string name, tex; public bool outline; public int[] idx; }
    class Shape { public string name; public int[] vi; public Vector3[] d; }
    class Model
    {
        public List<Bone> bones = new List<Bone>();
        public Vector3[] pos, nrm; public Vector2[] uv; public BoneWeight[] bw;
        public List<Sub> subs = new List<Sub>();
        public List<Shape> shapes = new List<Shape>();
        public List<KeyValuePair<int, string>> jiggle = new List<KeyValuePair<int, string>>();
        // chibi block (optional)
        public bool hasChibi; public float chibiScale; public Vector3[] chibiJoints, chibiPos, chibiNrm; public List<Vector3[]> chibiShapes;
        // chibi head block (optional): the base chibi head as a triangle soup on the head bone, textured with chibi_face.png
        public Vector3[] headPos, headNrm; public Vector2[] headUv; public int headBone;
    }

    static string Str(BinaryReader r) { int n = r.ReadInt32(); return System.Text.Encoding.UTF8.GetString(r.ReadBytes(n)); }
    static Vector3 V3(BinaryReader r) { float x = r.ReadSingle(), y = r.ReadSingle(), z = r.ReadSingle(); return new Vector3(x, y, z); }

    static Model Read(string path)
    {
        var m = new Model();
        using (var r = new BinaryReader(File.OpenRead(path)))
        {
            if (new string(r.ReadChars(4)) != "LLM1") throw new Exception("bad model file " + path);
            int nb = r.ReadInt32();
            for (int i = 0; i < nb; i++)
            {
                var b = new Bone(); b.name = Str(r); b.parent = r.ReadInt32(); b.pos = V3(r); b.human = Str(r); m.bones.Add(b);
            }
            int nv = r.ReadInt32();
            m.pos = new Vector3[nv]; m.nrm = new Vector3[nv]; m.uv = new Vector2[nv]; m.bw = new BoneWeight[nv];
            for (int i = 0; i < nv; i++) m.pos[i] = V3(r);
            for (int i = 0; i < nv; i++) m.nrm[i] = V3(r);
            for (int i = 0; i < nv; i++) { float u = r.ReadSingle(), v = r.ReadSingle(); m.uv[i] = new Vector2(u, v); }
            for (int i = 0; i < nv; i++)
            {
                var w = new BoneWeight();
                w.boneIndex0 = r.ReadInt32(); w.boneIndex1 = r.ReadInt32(); w.boneIndex2 = r.ReadInt32(); w.boneIndex3 = r.ReadInt32();
                w.weight0 = r.ReadSingle(); w.weight1 = r.ReadSingle(); w.weight2 = r.ReadSingle(); w.weight3 = r.ReadSingle();
                m.bw[i] = w;
            }
            int ns = r.ReadInt32();
            for (int i = 0; i < ns; i++)
            {
                var s = new Sub(); s.name = Str(r); s.tex = Str(r); s.outline = r.ReadInt32() != 0;
                int n = r.ReadInt32(); s.idx = new int[n];
                for (int k = 0; k < n; k++) s.idx[k] = r.ReadInt32();
                m.subs.Add(s);
            }
            int nsh = r.ReadInt32();
            for (int i = 0; i < nsh; i++)
            {
                var s = new Shape(); s.name = Str(r); int n = r.ReadInt32(); s.vi = new int[n]; s.d = new Vector3[n];
                for (int k = 0; k < n; k++) { s.vi[k] = r.ReadInt32(); s.d[k] = V3(r); }
                m.shapes.Add(s);
            }
            int nj = r.ReadInt32();
            for (int i = 0; i < nj; i++) { int b = r.ReadInt32(); m.jiggle.Add(new KeyValuePair<int, string>(b, Str(r))); }
            if (r.BaseStream.Position + 4 <= r.BaseStream.Length && new string(r.ReadChars(4)) == "CHB1")
            {
                m.hasChibi = true;
                m.chibiScale = r.ReadSingle();
                int cb = r.ReadInt32();
                if (cb != nb) throw new Exception("chibi joints " + cb + " != bones " + nb);
                m.chibiJoints = new Vector3[cb];
                for (int i = 0; i < cb; i++) m.chibiJoints[i] = V3(r);
                int cv = r.ReadInt32();
                if (cv != nv) throw new Exception("chibi vertices " + cv + " != " + nv);
                m.chibiPos = new Vector3[cv]; m.chibiNrm = new Vector3[cv];
                for (int i = 0; i < cv; i++) m.chibiPos[i] = V3(r);
                for (int i = 0; i < cv; i++) m.chibiNrm[i] = V3(r);
                int cs = r.ReadInt32();
                if (cs != ns2(m)) throw new Exception("chibi shapes " + cs + " != " + m.shapes.Count);
                m.chibiShapes = new List<Vector3[]>();
                for (int i = 0; i < cs; i++)
                {
                    int n = r.ReadInt32();
                    if (n != m.shapes[i].vi.Length) throw new Exception("chibi shape " + m.shapes[i].name + " size");
                    var d = new Vector3[n];
                    for (int k = 0; k < n; k++) d[k] = V3(r);
                    m.chibiShapes.Add(d);
                }
                if (r.BaseStream.Position + 4 <= r.BaseStream.Length && new string(r.ReadChars(4)) == "CHH1")
                {
                    int hn = r.ReadInt32(); m.headBone = r.ReadInt32();
                    m.headPos = new Vector3[hn]; m.headNrm = new Vector3[hn]; m.headUv = new Vector2[hn];
                    for (int i = 0; i < hn; i++) m.headPos[i] = V3(r);
                    for (int i = 0; i < hn; i++) m.headNrm[i] = V3(r);
                    for (int i = 0; i < hn; i++) m.headUv[i] = new Vector2(r.ReadSingle(), r.ReadSingle());
                }
            }
        }
        return m;
    }

    static void EnsureDir(string assetDir)
    {
        Directory.CreateDirectory(Path.Combine(ProjectDir, assetDir));
    }

    // ------------------------------------------------------------------ shared assets

    static ScriptableObject JiggleSettings(string kind)
    {
        string p = Root + "/Shared/Jiggle" + kind + ".asset";
        var so = AssetDatabase.LoadAssetAtPath<ScriptableObject>(p);
        if (so == null)
        {
            var t = Type.GetType("JigglePhysicsPlugin.JiggleSettings, JigglePhysicsPlugin", true);
            so = ScriptableObject.CreateInstance(t);
            so.name = kind;
            AssetDatabase.CreateAsset(so, p);
        }
        // gravity, friction, angleElasticity, blend
        float[] v = kind == "Hair" ? new[] { 0.10f, 0.55f, 0.45f, 0.5f }
                  : kind == "Skirt" ? new[] { 0.15f, 0.55f, 0.55f, 0.45f }
                  : kind == "Breast" ? new[] { 0.0f, 0.6f, 0.7f, 0.25f }
                  : new[] { 0.10f, 0.6f, 0.5f, 0.4f };
        var s = new SerializedObject(so);
        s.FindProperty("gravityMultiplier").floatValue = v[0];
        s.FindProperty("friction").floatValue = v[1];
        s.FindProperty("angleElasticity").floatValue = v[2];
        s.FindProperty("blend").floatValue = v[3];
        s.FindProperty("airDrag").floatValue = 0.1f;
        s.FindProperty("lengthElasticity").floatValue = 0.8f;
        s.FindProperty("elasticitySoften").floatValue = 0f;
        s.FindProperty("radiusMultiplier").floatValue = 0f;
        s.ApplyModifiedPropertiesWithoutUndo();
        EditorUtility.SetDirty(so);
        return so;
    }

    static AnimationClip PlaceholderClip(string name)
    {
        string p = Root + "/Shared/Anim/" + name + ".anim";
        var c = AssetDatabase.LoadAssetAtPath<AnimationClip>(p);
        if (c != null) return c;
        c = new AnimationClip { name = name };
        // one muscle curve so that the clip is a humanoid clip and is not stripped
        c.SetCurve("", typeof(Animator), "Spine Front-Back", AnimationCurve.Constant(0, 1, 0));
        AssetDatabase.CreateAsset(c, p);
        return c;
    }

    static AnimatorController PlaceholderController(string name, string[] clips)
    {
        string p = Root + "/Shared/Anim/" + name + ".controller";
        var c = AssetDatabase.LoadAssetAtPath<AnimatorController>(p);
        if (c != null) return c;
        c = AnimatorController.CreateAnimatorControllerAtPath(p);
        var sm = c.layers[0].stateMachine;
        foreach (var n in clips)
        {
            var st = sm.AddState(n);
            st.motion = PlaceholderClip(n);
        }
        EditorUtility.SetDirty(c);
        return c;
    }

    public static void Shared()
    {
        EnsureDir(Root + "/Shared/Anim");
        AssetDatabase.Refresh();
        foreach (var k in new[] { "Hair", "Skirt", "Breast", "Other" }) JiggleSettings(k);
        PlaceholderController("PlayerAvatarBase", BaseClips);
        PlaceholderController("SmolDeathController", DeathClips);
        AssetDatabase.SaveAssets();
    }

    // ------------------------------------------------------------------ one model

    static Texture2D ImportTexture(string src, string dstAsset, bool isPreview)
    {
        string dst = Path.Combine(ProjectDir, dstAsset);
        if (!File.Exists(dst) || File.GetLastWriteTimeUtc(src) > File.GetLastWriteTimeUtc(dst)) File.Copy(src, dst, true);
        AssetDatabase.ImportAsset(dstAsset, ImportAssetOptions.ForceSynchronousImport);
        var imp = (TextureImporter)AssetImporter.GetAtPath(dstAsset);
        imp.textureType = TextureImporterType.Default;
        imp.sRGBTexture = true;
        imp.alphaIsTransparency = isPreview;
        imp.mipmapEnabled = !isPreview;
        imp.maxTextureSize = isPreview ? 256 : 1024;
        imp.wrapMode = isPreview ? TextureWrapMode.Clamp : TextureWrapMode.Repeat;
        imp.textureCompression = TextureImporterCompression.Compressed;
        imp.npotScale = TextureImporterNPOTScale.None;
        imp.SaveAndReimport();
        return AssetDatabase.LoadAssetAtPath<Texture2D>(dstAsset);
    }

    static int ns2(Model m) { return m.shapes.Count; }

    static Transform[] BuildSkeleton(Model m, Transform armature, string prefix, Vector3[] joints = null)
    {
        var t = new Transform[m.bones.Count];
        for (int i = 0; i < t.Length; i++)
        {
            var b = m.bones[i];
            var go = new GameObject(prefix + b.name);
            t[i] = go.transform;
            t[i].SetParent(b.parent < 0 ? armature : t[b.parent], false);
            t[i].position = armature.TransformPoint(joints != null ? joints[i] : b.pos);   // armature at the model origin, identity
        }
        return t;
    }

    static Mesh BuildMesh(Model m, string name, Vector3[] pos, Vector3[] nrm, List<Vector3[]> shapeDeltas, Transform[] t, Transform meshSpace)
    {
        var mesh = new Mesh { name = name };
        var uv = m.uv; var bw = m.bw;
        int baseCount = pos.Length;
        bool extra = shapeDeltas != null && m.headPos != null;      // the chibi mesh also carries the base head
        if (extra)
        {
            int hn = m.headPos.Length;
            var p2 = new Vector3[baseCount + hn]; var n2 = new Vector3[baseCount + hn];
            var u2 = new Vector2[baseCount + hn]; var b2 = new BoneWeight[baseCount + hn];
            Array.Copy(pos, p2, baseCount); Array.Copy(nrm, n2, baseCount); Array.Copy(uv, u2, baseCount); Array.Copy(bw, b2, baseCount);
            Array.Copy(m.headPos, 0, p2, baseCount, hn); Array.Copy(m.headNrm, 0, n2, baseCount, hn); Array.Copy(m.headUv, 0, u2, baseCount, hn);
            for (int i = 0; i < hn; i++) b2[baseCount + i] = new BoneWeight { boneIndex0 = m.headBone, weight0 = 1f };
            pos = p2; nrm = n2; uv = u2; bw = b2;
        }
        if (pos.Length > 65535) mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        mesh.vertices = pos; mesh.normals = nrm; mesh.uv = uv; mesh.boneWeights = bw;
        mesh.subMeshCount = m.subs.Count + (extra ? 1 : 0);
        for (int i = 0; i < m.subs.Count; i++) mesh.SetTriangles(m.subs[i].idx, i, false);
        if (extra)
        {
            var hi = new int[m.headPos.Length];
            for (int i = 0; i < hi.Length; i++) hi[i] = baseCount + i;
            mesh.SetTriangles(hi, m.subs.Count, false);
        }
        var bind = new Matrix4x4[t.Length];
        for (int i = 0; i < t.Length; i++) bind[i] = t[i].worldToLocalMatrix * meshSpace.localToWorldMatrix;
        mesh.bindposes = bind;
        var zero = new Vector3[pos.Length];
        for (int si = 0; si < m.shapes.Count; si++)
        {
            var s = m.shapes[si];
            var src = shapeDeltas != null ? shapeDeltas[si] : s.d;
            var d = new Vector3[pos.Length];
            for (int k = 0; k < s.vi.Length; k++) d[s.vi[k]] = src[k];
            mesh.AddBlendShapeFrame(s.name, 100f, d, zero, zero);
        }
        mesh.RecalculateBounds();
        mesh.RecalculateTangents();
        return mesh;
    }

    static int Find(Model m, string human) { return m.bones.FindIndex(b => b.human == human); }

    // turn the A-pose arms to a T-pose (humanoid avatars are defined in T-pose)
    static void TPose(Model m, Transform[] t, Transform root)
    {
        foreach (var side in new[] { "Left", "Right" })
        {
            int a = Find(m, side + "UpperArm"), h = Find(m, side + "Hand");
            if (a < 0 || h < 0) continue;
            Vector3 dir = root.InverseTransformDirection(t[h].position - t[a].position).normalized;
            Vector3 want = side == "Left" ? Vector3.left : Vector3.right;
            t[a].rotation = root.rotation * Quaternion.FromToRotation(dir, want) * Quaternion.Inverse(root.rotation) * t[a].rotation;
        }
    }

    static Avatar BuildAvatar(Model m, Transform[] t, GameObject avatarRoot, Transform armature, string assetPath)
    {
        var human = new List<HumanBone>();
        for (int i = 0; i < t.Length; i++)
        {
            if (string.IsNullOrEmpty(m.bones[i].human)) continue;
            var hb = new HumanBone { boneName = t[i].name, humanName = m.bones[i].human };
            hb.limit.useDefaultValues = true;
            human.Add(hb);
        }
        var skel = new List<SkeletonBone>();
        Action<Transform> add = null;
        add = tr =>
        {
            skel.Add(new SkeletonBone { name = tr.name, position = tr.localPosition, rotation = tr.localRotation, scale = tr.localScale });
            foreach (Transform c in tr) add(c);
        };
        skel.Add(new SkeletonBone { name = avatarRoot.name, position = Vector3.zero, rotation = Quaternion.identity, scale = Vector3.one });
        add(armature);
        var desc = new HumanDescription
        {
            human = human.ToArray(), skeleton = skel.ToArray(),
            upperArmTwist = 0.5f, lowerArmTwist = 0.5f, upperLegTwist = 0.5f, lowerLegTwist = 0.5f,
            armStretch = 0.05f, legStretch = 0.05f, feetSpacing = 0f, hasTranslationDoF = false
        };
        var av = AvatarBuilder.BuildHumanAvatar(avatarRoot, desc);
        av.name = Path.GetFileNameWithoutExtension(assetPath);
        if (!av.isValid || !av.isHuman) throw new Exception("avatar not valid/human: " + assetPath);
        AssetDatabase.DeleteAsset(assetPath);
        AssetDatabase.CreateAsset(av, assetPath);
        return av;
    }

    // ---- SIFAS home-screen motions (Import/<key>/anim/<slot>.bin, written by tools/sifas_motion.py) ----

    /// <summary>controller slot (anim file name) -> the base controller's clip it replaces</summary>
    static readonly Dictionary<string, string> MotionSlots = new Dictionary<string, string>
    {
        { "Stand", "Stand" },
        { "SpecialIdle", "anm_eve_chr1052_00_idle01_loop" },
    };

    /// <summary>base clips that get the same baked motion as a slot: the menu / selection-screen idle (the base mod's
    /// hands-on-hips pose) plays the SIFAS home-screen idle too</summary>
    static readonly Dictionary<string, string[]> MotionAlso = new Dictionary<string, string[]>
    {
        { "Stand", new[] { "anm_min_eve_chr1052_00_idle01_loop" } },
    };

    /// <summary>the clip curve name of a humanoid muscle (fingers are spelled differently from HumanTrait)</summary>
    static string MuscleAttr(string n)
    {
        var p = n.Split(' ');
        var fingers = new[] { "Thumb", "Index", "Middle", "Ring", "Little" };
        if (p.Length >= 3 && (p[0] == "Left" || p[0] == "Right") && fingers.Contains(p[1]))
            return p[2] == "Spread" ? p[0] + "Hand." + p[1] + ".Spread" : p[0] + "Hand." + p[1] + "." + p[2] + " " + p[3];
        return n;
    }

    /// <summary>
    /// Bakes the SIFAS motions into humanoid clips for this avatar and returns an override of the base controller
    /// with them (null when there are none). Our skeleton has identity rest rotations in its A-pose, the same pose
    /// as the SIFAS skeleton, so each frame's per-bone world rotation delta is set as the bone's world rotation and
    /// the muscles are read back with a HumanPoseHandler. The skeleton is left as it was (T-pose).
    /// </summary>
    static RuntimeAnimatorController BakeMotions(Model m, Transform[] t, GameObject root, Avatar av, string src, string dir, string key)
    {
        string adir = Path.Combine(src, "anim");
        if (!Directory.Exists(adir)) return null;
        var baseCtrl = AssetDatabase.LoadAssetAtPath<AnimatorController>(Root + "/Shared/Anim/PlayerAvatarBase.controller");
        var ov = new AnimatorOverrideController(baseCtrl) { name = key + "Controller" };
        var lp = t.Select(x => x.localPosition).ToArray();
        var lr = t.Select(x => x.localRotation).ToArray();
        var byHuman = new Dictionary<string, Transform>();
        for (int i = 0; i < t.Length; i++)
            if (!string.IsNullOrEmpty(m.bones[i].human)) byHuman[m.bones[i].human] = t[i];
        int hips = Find(m, "Hips");
        Vector3 hipsRest = root.transform.InverseTransformPoint(t[hips].position);
        float footY = new[] { "LeftFoot", "LeftToes", "RightFoot", "RightToes" }.Where(byHuman.ContainsKey)
            .Select(h => root.transform.InverseTransformPoint(byHuman[h].position).y).DefaultIfEmpty(0f).Min();
        // soles: a frame whose lowest vertex would go under the floor (the model root) is lifted until it touches it.
        // Mari's and Rin's idle clips dipped up to 26 mm into the floor (knee bends scaled from SIFAS); nothing is
        // lowered, so a foot that lifts still lifts (2026-12-21)
        var bodySmr = root.transform.Find("Body")?.GetComponent<SkinnedMeshRenderer>();
        var soleMesh = new Mesh();
        var hph = new HumanPoseHandler(av, root.transform);
        var pose = new HumanPose();
        string[] mus = HumanTrait.MuscleName.Select(MuscleAttr).ToArray();
        int made = 0;
        foreach (var slot in MotionSlots)
        {
            string f = Path.Combine(adir, slot.Key + ".bin");
            if (!File.Exists(f)) continue;
            using (var r = new BinaryReader(File.OpenRead(f)))
            {
                if (new string(r.ReadChars(4)) != "LLA1") throw new Exception("not an LLA1 file: " + f);
                int nb = r.ReadInt32(), nf = r.ReadInt32();
                float fps = r.ReadSingle();
                var names = new string[nb];
                for (int i = 0; i < nb; i++) names[i] = Str(r);
                float sifHip = r.ReadSingle();
                float scale = (hipsRest.y - footY) / sifHip;
                float maxLift = 0f;
                var curves = new AnimationCurve[mus.Length + 7];
                for (int i = 0; i < curves.Length; i++) curves[i] = new AnimationCurve();
                for (int fr = 0; fr < nf; fr++)
                {
                    Vector3 dp = V3(r);
                    var q = new Quaternion[nb];
                    for (int i = 0; i < nb; i++) q[i] = new Quaternion(r.ReadSingle(), r.ReadSingle(), r.ReadSingle(), r.ReadSingle());
                    foreach (var tr in t) tr.rotation = root.transform.rotation;          // the A-pose
                    t[hips].position = root.transform.TransformPoint(hipsRest + dp * scale);
                    for (int i = 0; i < nb; i++)
                        if (byHuman.TryGetValue(names[i], out var tr)) tr.rotation = root.transform.rotation * q[i];
                    if (bodySmr != null)
                    {
                        bodySmr.BakeMesh(soleMesh, true);
                        float lo = float.MaxValue;
                        foreach (var v in soleMesh.vertices)
                            lo = Mathf.Min(lo, root.transform.InverseTransformPoint(bodySmr.transform.TransformPoint(v)).y);
                        if (lo < 0f)
                        {
                            t[hips].position += root.transform.up * -lo;
                            maxLift = Mathf.Max(maxLift, -lo);
                        }
                    }
                    hph.GetHumanPose(ref pose);
                    float time = fr / fps;
                    for (int i = 0; i < mus.Length; i++) curves[i].AddKey(time, pose.muscles[i]);
                    var bp = pose.bodyPosition; var bq = pose.bodyRotation;
                    float[] rv = { bp.x, bp.y, bp.z, bq.x, bq.y, bq.z, bq.w };
                    for (int i = 0; i < 7; i++) curves[mus.Length + i].AddKey(time, rv[i]);
                }
                if (maxLift > 0.001f) Debug.Log("LLIMPORT soles " + key + " " + slot.Key + " lifted up to " + (maxLift * 1000f).ToString("0") + " mm");
                var clip = new AnimationClip { name = key + "_" + slot.Key, frameRate = fps };
                for (int i = 0; i < mus.Length; i++) clip.SetCurve("", typeof(Animator), mus[i], curves[i]);
                string[] rn = { "RootT.x", "RootT.y", "RootT.z", "RootQ.x", "RootQ.y", "RootQ.z", "RootQ.w" };
                for (int i = 0; i < 7; i++) clip.SetCurve("", typeof(Animator), rn[i], curves[mus.Length + i]);
                clip.EnsureQuaternionContinuity();
                var cs = AnimationUtility.GetAnimationClipSettings(clip);
                cs.loopTime = slot.Key == "Stand";
                cs.loopBlendOrientation = cs.loopBlendPositionY = cs.loopBlendPositionXZ = true;      // root motion baked into
                cs.keepOriginalOrientation = cs.keepOriginalPositionY = cs.keepOriginalPositionXZ = true;  // the pose: in place
                AnimationUtility.SetAnimationClipSettings(clip, cs);
                string cp = dir + "/" + key + "_" + slot.Key + ".anim";
                AssetDatabase.DeleteAsset(cp);
                AssetDatabase.CreateAsset(clip, cp);
                ov[slot.Value] = clip;
                if (MotionAlso.TryGetValue(slot.Key, out var also))
                    foreach (var a in also) ov[a] = clip;
                made++;
            }
        }
        hph.Dispose();
        UnityEngine.Object.DestroyImmediate(soleMesh);
        for (int i = 0; i < t.Length; i++) { t[i].localPosition = lp[i]; t[i].localRotation = lr[i]; }
        if (made == 0) return null;
        string op = dir + "/" + key + "Controller.overrideController";
        AssetDatabase.DeleteAsset(op);
        AssetDatabase.CreateAsset(ov, op);
        return ov;
    }

    /// <summary>
    /// Second pass over the baked idle clips, played through the real Animator: the humanoid retarget does not give
    /// back the baked skeleton exactly (soles still -7..+4 mm after BakeMotions' lift), so at every key the
    /// clip's body height (RootT.y, in human-scale units) is moved by the lowest Body vertex, up or down, until the
    /// standing foot is on the model root. Idle clips have no hops (the lowest vertex is always a planted sole);
    /// a correction is capped at 5 cm.
    /// </summary>
    static void PlantSoles(Animator anim, Transform[] t, string dir, string key)
    {
        var root = anim.gameObject;
        var bodySmr = root.transform.Find("Body")?.GetComponent<SkinnedMeshRenderer>();
        if (bodySmr == null) return;
        var lp = t.Select(x => x.localPosition).ToArray();
        var lr = t.Select(x => x.localRotation).ToArray();
        Vector3 rp = root.transform.localPosition; Quaternion rr = root.transform.localRotation;
        var mesh = new Mesh();
        float hs = anim.humanScale > 0f ? anim.humanScale : 1f;
        var bind = EditorCurveBinding.FloatCurve("", typeof(Animator), "RootT.y");
        foreach (var slot in MotionSlots.Keys)
        {
            string cp = dir + "/" + key + "_" + slot + ".anim";
            var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(cp);
            if (clip == null) continue;
            var curve = AnimationUtility.GetEditorCurve(clip, bind);
            if (curve == null) continue;
            float worst = 0f;
            for (int pass = 0; pass < 3; pass++)
            {
                var keys = curve.keys;
                worst = 0f;
                for (int k = 0; k < keys.Length; k++)
                {
                    clip.SampleAnimation(root, keys[k].time);
                    root.transform.localPosition = rp; root.transform.localRotation = rr;
                    bodySmr.BakeMesh(mesh, true);
                    float lo = float.MaxValue;
                    foreach (var v in mesh.vertices)
                        lo = Mathf.Min(lo, root.transform.InverseTransformPoint(bodySmr.transform.TransformPoint(v)).y);
                    lo = Mathf.Clamp(lo, -0.05f, 0.05f);
                    worst = Mathf.Max(worst, Mathf.Abs(lo));
                    keys[k].value -= lo / hs;
                }
                curve.keys = keys;
                for (int k = 0; k < keys.Length; k++) curve.SmoothTangents(k, 0f);
                AnimationUtility.SetEditorCurve(clip, bind, curve);
                if (worst < 0.0005f) break;
            }
            EditorUtility.SetDirty(clip);
            Debug.Log("LLIMPORT plant " + key + " " + slot + " residual before last pass " + (worst * 1000f).ToString("0.0") + " mm");
        }
        AssetDatabase.SaveAssets();
        UnityEngine.Object.DestroyImmediate(mesh);
        for (int i = 0; i < t.Length; i++) { t[i].localPosition = lp[i]; t[i].localRotation = lr[i]; }
        root.transform.localPosition = rp; root.transform.localRotation = rr;
    }

    /// <summary>
    /// "LLSole" markers under the foot bones at the sole (the Body vertices within 4 mm of each foot's lowest point,
    /// thinned to the extremes: heel, toe tip, edges). The plugin's sole grounding (ModdedModelPlayerAvatar) lifts
    /// the model when a clip it does not own (the game's crouch, walk...) would push one of them under the floor.
    /// </summary>
    static void AddSoleMarkers(Model m, Transform[] t, SkinnedMeshRenderer smr)
    {
        var mesh = smr.sharedMesh; var bp = mesh.bindposes; var bw = mesh.boneWeights; var vs = mesh.vertices;
        int made = 0;
        foreach (var side in new[] { "Left", "Right" })
        {
            int foot = Find(m, side + "Foot");
            if (foot < 0) continue;
            // the foot and every bone under it (toes, shoe accessories)
            var chain = new HashSet<int>();
            for (int i = 0; i < m.bones.Count; i++)
                for (int b = i; b >= 0; b = m.bones[b].parent)
                    if (b == foot) { chain.Add(i); break; }
            var cand = Enumerable.Range(0, vs.Length).Where(v => chain.Contains(bw[v].boneIndex0)).ToList();
            if (cand.Count == 0) continue;
            float lo = cand.Min(v => vs[v].y);
            var band = cand.Where(v => vs[v].y < lo + 0.004f).ToList();
            var pick = new HashSet<int>();
            Func<int, float>[] dirs = { v => vs[v].x, v => -vs[v].x, v => vs[v].z, v => -vs[v].z,
                v => vs[v].x + vs[v].z, v => vs[v].x - vs[v].z, v => -vs[v].x + vs[v].z, v => -vs[v].x - vs[v].z, v => -vs[v].y };
            foreach (var f in dirs) pick.Add(band.OrderByDescending(f).First());
            foreach (int v in pick)
            {
                var mk = new GameObject("LLSole").transform;
                mk.SetParent(t[bw[v].boneIndex0], false);
                mk.localPosition = bp[bw[v].boneIndex0].MultiplyPoint3x4(vs[v]);
                made++;
            }
        }
        if (made == 0) Debug.Log("LLIMPORT soles: no sole markers for " + smr.transform.root.name);
    }

    static void AddJiggle(Model m, Transform[] t)
    {
        var type = Type.GetType("JigglePhysicsPlugin.JiggleRigBuilder, JigglePhysicsPlugin", true);
        foreach (var j in m.jiggle)
        {
            // chest bones stay static, whatever the converted data says: the girls are high-school students. Older
            // model.bin files (the µ's winter uniforms, converted before that rule) still list Left/RightBreast_Dyna.
            if (t[j.Key].name.IndexOf("Breast", StringComparison.OrdinalIgnoreCase) >= 0 || j.Value == "Breast") continue;
            var c = t[j.Key].gameObject.AddComponent(type);
            var s = new SerializedObject(c);
            s.FindProperty("rootTransform").objectReferenceValue = t[j.Key];
            s.FindProperty("jiggleSettings").objectReferenceValue = JiggleSettings(j.Value);
            s.ApplyModifiedPropertiesWithoutUndo();
        }
    }

    public static void ImportModel(string key)
    {
        string src = Path.Combine(ImportDir, key);
        var m = Read(Path.Combine(src, "model.bin"));
        string dir = Root + "/" + key;
        EnsureDir(dir);
        EnsureDir(Root + "/previews");
        AssetDatabase.Refresh();

        // --- materials
        var shader = Shader.Find("Custom/UmamusumeToon_Clothing");
        var mats = new Material[m.subs.Count];
        for (int i = 0; i < mats.Length; i++)
        {
            var s = m.subs[i];
            string tn = Path.GetFileNameWithoutExtension(s.tex);
            var tex = ImportTexture(Path.Combine(src, s.tex), dir + "/" + tn + ".png", false);
            string shadeFile = Path.Combine(src, tn + "_shade.png");
            var shade = File.Exists(shadeFile) ? ImportTexture(shadeFile, dir + "/" + tn + "_shade.png", false) : tex;
            string mp = dir + "/" + key + "_" + s.name + ".mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(mp);
            if (mat == null) { mat = new Material(shader); AssetDatabase.CreateAsset(mat, mp); }
            mat.shader = shader;
            mat.name = key + "_" + s.name;
            mat.SetTexture("_MainTex", tex);
            // shadow side: a warm shade map (tools/make_shade.py; SIFAS rips have none, and the main texture there
            // made the shadow side a dim grey copy). Face parts keep the main texture: they take no shadow
            mat.SetTexture("_ShadowTex", s.name.StartsWith("Face") ? tex : shade);
            // no outline on the face parts: the rips flag Mouth and Lips as outlined, but SIFAS gives the mouth almost
            // no outline (vertex colour R, its outline weight, is 0 on 550 of the 737 mouth vertices); drawn at full
            // width the inverted-hull shells of the mouth interior and lips stuck out as dark creases at the corners
            // of an open mouth
            mat.SetFloat("_OutlineWidth", s.outline && !s.name.StartsWith("Face") ? 1.0f : 0f);
            mat.SetFloat("_OutlineDarkness", 0.2f);
            mat.SetFloat("_MatcapStrength", 0f);
            mat.SetFloat("_SpecularStrength", 0f);
            mat.SetFloat("_RimStrength", 0f);
            mat.SetFloat("_RflStrength", 0f);
            mat.SetFloat("_ApRimOn", 0f);
            mat.SetFloat("_EmissionStrength", 0f);
            mat.SetFloat("_ShadowStrength", s.name.StartsWith("Face") ? 0f : 1f);
            mat.SetFloat("_ShadowThreshold", 0.5f);
            mat.SetFloat("_ShadowSoftness", 0.01f);
            // the levels are lit in cold teal: at the Uma value 0.5 the light colour turned the pale SIFAS skin grey and
            // the vest green-grey; 0.2 keeps the painted colours. Brightness stays at or under 1: past it (Uma's 1.3) the
            // pale SIFAS colours went HDR and the game camera's bloom washed the face out into a glow
            mat.SetFloat("_LightColorStrength", 0.2f);
            mat.SetFloat("_LightIntensityScale", 0.7f);
            mat.SetFloat("_BrightnessClamp", 1.0f);
            mat.SetFloat("_AmbientStrength", 0.3f);
            mat.SetFloat("_MinBrightness", 0.01f);
            mat.SetFloat("_Cutoff", 0.5f);
            // face parts (skin, eyes, mouth) draw just past the opaque queue: the built-in pipeline gives objects
            // there no shadows, so the bangs never darken the eyes and the rounded face normals (convert.py) show
            // no shadow acne. The shader still writes depth, so the face sorts like an opaque surface.
            mat.renderQueue = s.name.StartsWith("Face") ? 2501 : -1;
            EditorUtility.SetDirty(mat);
            mats[i] = mat;
        }

        // --- hierarchy (A-pose, identity rotations)
        var root = new GameObject(key);
        var armature = new GameObject("Armature").transform;
        armature.SetParent(root.transform, false);
        var t = BuildSkeleton(m, armature, "");

        // --- mesh
        var mesh = BuildMesh(m, key + "_mesh", m.pos, m.nrm, null, t, root.transform);
        string meshPath = dir + "/" + key + "_mesh.asset";
        AssetDatabase.DeleteAsset(meshPath);
        AssetDatabase.CreateAsset(mesh, meshPath);

        int hips = Find(m, "Hips"), head = Find(m, "Head");
        var body = new GameObject("Body");
        body.transform.SetParent(root.transform, false);
        var smr = body.AddComponent<SkinnedMeshRenderer>();
        smr.sharedMesh = mesh; smr.bones = t; smr.rootBone = t[hips]; smr.sharedMaterials = mats;
        smr.updateWhenOffscreen = false;
        smr.localBounds = new Bounds(new Vector3(0, 0.1f, 0), new Vector3(1.6f, 2.2f, 1.6f));

        // --- chibi: own skeleton (names prefixed so that the two avatars never mix); with the chibi block also its
        // own baked mesh, otherwise the body mesh with an enlarged head bone
        var smol = new GameObject("Smol");
        smol.transform.SetParent(root.transform, false);
        var sArm = new GameObject("S_Armature").transform;
        sArm.SetParent(smol.transform, false);
        var st = BuildSkeleton(m, sArm, "S_", m.hasChibi ? m.chibiJoints : null);
        var sMeshGo = new GameObject("Mesh");
        sMeshGo.transform.SetParent(smol.transform, false);
        var smesh = mesh;
        if (m.hasChibi)
        {
            smesh = BuildMesh(m, key + "_chibi", m.chibiPos, m.chibiNrm, m.chibiShapes, st, sMeshGo.transform);
            string cmPath = dir + "/" + key + "_chibi.asset";
            AssetDatabase.DeleteAsset(cmPath);
            AssetDatabase.CreateAsset(smesh, cmPath);
        }
        var ssmr = sMeshGo.AddComponent<SkinnedMeshRenderer>();
        var smats = mats;
        if (m.hasChibi && m.headPos != null)
        {
            // the chibi's head: the face material's settings with the painted face texture, no outline
            string ft = dir + "/chibi_face.png";
            File.Copy(Path.Combine(src, "chibi_face.png"), Path.Combine(ProjectDir, ft), true);
            AssetDatabase.ImportAsset(ft, ImportAssetOptions.ForceUpdate);
            int fi = m.subs.FindIndex(x => x.name.StartsWith("Face"));
            var hm = new Material(mats[fi < 0 ? 0 : fi]) { name = key + "_ChibiFace" };
            hm.mainTexture = AssetDatabase.LoadAssetAtPath<Texture2D>(ft);
            hm.SetFloat("_OutlineWidth", 0f);
            hm.SetFloat("_ShadowStrength", 0f);
            string hmPath = dir + "/" + key + "_ChibiFace.mat";
            AssetDatabase.DeleteAsset(hmPath);
            AssetDatabase.CreateAsset(hm, hmPath);
            smats = new Material[mats.Length + 1];
            Array.Copy(mats, smats, mats.Length);
            smats[mats.Length] = hm;
        }
        ssmr.sharedMesh = smesh; ssmr.bones = st; ssmr.rootBone = st[hips]; ssmr.sharedMaterials = smats;
        ssmr.localBounds = new Bounds(new Vector3(0, 0.3f, 0), new Vector3(2.5f, 3f, 2.5f));

        // --- avatars (T-pose)
        TPose(m, t, root.transform);
        TPose(m, st, root.transform);
        if (!m.hasChibi) st[head].localScale = Vector3.one * SmolHeadScale;
        smol.SetActive(false);
        var av = BuildAvatar(m, t, root, armature, dir + "/" + key + "Avatar.asset");
        var motionCtrl = BakeMotions(m, t, root, av, src, dir, key);
        // the chibi avatar is built with Smol as its root (as in the base mod); Smol is detached for that
        smol.transform.SetParent(null, false);
        smol.SetActive(true);
        var sav = BuildAvatar(m, st, smol, sArm, dir + "/" + key + "SmolAvatar.asset");
        smol.transform.SetParent(root.transform, false);
        smol.transform.localScale = Vector3.one * (m.hasChibi ? m.chibiScale : SmolScale);
        smol.transform.localPosition = new Vector3(0, SmolLift, 0);

        var eye = new GameObject("SmolEyePosition").transform;
        eye.SetParent(smol.transform, false);
        int le = Find(m, "LeftEye"), re = Find(m, "RightEye");
        Vector3 eyeWorld = le >= 0 && re >= 0 ? (st[le].position + st[re].position) * 0.5f : st[head].position;
        eye.position = eyeWorld + root.transform.forward * 0.05f;

        var anim = root.AddComponent<Animator>();
        anim.avatar = av; anim.applyRootMotion = true; anim.cullingMode = AnimatorCullingMode.CullUpdateTransforms;
        anim.runtimeAnimatorController = motionCtrl ?? AssetDatabase.LoadAssetAtPath<AnimatorController>(Root + "/Shared/Anim/PlayerAvatarBase.controller");
        if (motionCtrl != null) PlantSoles(anim, t, dir, key);
        AddSoleMarkers(m, t, smr);
        var sanim = smol.AddComponent<Animator>();
        sanim.avatar = sav; sanim.applyRootMotion = true; sanim.cullingMode = AnimatorCullingMode.CullUpdateTransforms;

        AddJiggle(m, t);
        if (ChibiForm) AddJiggle(m, st);
        else UnityEngine.Object.DestroyImmediate(smol);   // the old skeleton chibis are discarded
        BuildPlush(src, dir, key, root);                  // chibi form = Puchiguru plush (when Import/<key>/plush.json exists)

        string prefabPath = dir + "/" + key + ".prefab";
        PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
        UnityEngine.Object.DestroyImmediate(root);

        // --- previews
        foreach (var suffix in new[] { "", "Chibi", "ChibiTalk" })
        {
            string pf = Path.Combine(src, "preview" + suffix + ".png");
            if (File.Exists(pf)) ImportTexture(pf, Root + "/previews/" + key + suffix + ".png", true);
        }
        Debug.Log("LLIMPORT ok " + key + " verts=" + m.pos.Length + " bones=" + t.Length + " shapes=" + m.shapes.Count
                  + " chibi=" + (m.hasChibi ? "baked x" + m.chibiScale.ToString("0.000") : "fallback")
                  + " motions=" + (motionCtrl != null ? motionCtrl.name : "base"));
    }

    // ------------------------------------------------------------------ chibi form: Puchiguru nesoberi plush

    [Serializable] class PlushMat { public string name, kind, tex; public float[] shadow, rim, tint; public int[] tris; }
    [Serializable] class PlushBone { public string name; public int parent; public float[] pos; }
    [Serializable] class PlushData { public float[] v, n, uv, eye, bmin, bmax, bw; public int[] bi; public int faceGrid; public PlushMat[] materials; public PlushBone[] bones; }

    const float PlushLength = 0.55f;     // nose-to-tail length in metres while crawling/tumbling
    const float PlushSmolScale = 0.6f;   // Smol root scale: the dead head instantiates Smol at an absolute 0.6

    // Smol (no Animator, no humanoid avatar: the plugin keeps the body's avatar and just swaps the visible object;
    // the plugin's PlushRig moves the bones in code and picks the face cell)
    //   Rig              bones Root/Body/{Head,ArmR,ArmL,LegR,LegL} (tools/puchi_plush.py rig), same scale as Mesh
    //   Mesh             SkinnedMeshRenderer, materials in the plush's own order (body / face, maybe an accessory);
    //                    the face material's texture is a faceGrid x faceGrid atlas of the game's faces
    //   SmolEyePosition  at the front of the face (crawl camera height)
    static void BuildPlush(string src, string dir, string key, GameObject root)
    {
        string jp = Path.Combine(src, "plush.json");
        if (!File.Exists(jp)) return;
        var d = JsonUtility.FromJson<PlushData>(File.ReadAllText(jp));
        int nv = d.v.Length / 3;
        var verts = new Vector3[nv]; var nrm = new Vector3[nv]; var uv = new Vector2[nv];
        for (int i = 0; i < nv; i++)
        {
            verts[i] = new Vector3(d.v[3 * i], d.v[3 * i + 1], d.v[3 * i + 2]);
            nrm[i] = new Vector3(d.n[3 * i], d.n[3 * i + 1], d.n[3 * i + 2]);
            uv[i] = new Vector2(d.uv[2 * i], d.uv[2 * i + 1]);
        }
        var mesh = new Mesh { name = key + "_plush" };
        mesh.vertices = verts; mesh.normals = nrm; mesh.uv = uv;
        mesh.subMeshCount = d.materials.Length;
        for (int k = 0; k < d.materials.Length; k++) mesh.SetTriangles(d.materials[k].tris, k);
        mesh.RecalculateBounds();
        string mp = dir + "/" + key + "_plush.asset";
        AssetDatabase.DeleteAsset(mp);
        AssetDatabase.CreateAsset(mesh, mp);

        var shader = Shader.Find("LoveLive/Plush");
        if (shader == null) throw new Exception("shader LoveLive/Plush missing");
        // see-through pieces (tulle, sheer ribbons; kind "alpha" from puchi_plush): blended, like the game draws them
        var alphaShader = Shader.Find("LoveLive/PlushAlpha");
        if (alphaShader == null) throw new Exception("shader LoveLive/PlushAlpha missing");
        var mats = new Material[d.materials.Length];
        for (int k = 0; k < mats.Length; k++)
        {
            var pm = d.materials[k];
            var tex = ImportTexture(Path.Combine(src, pm.tex), dir + "/" + pm.tex, false);
            string matPath = dir + "/" + key + "_Plush_" + pm.kind + k + ".mat";
            AssetDatabase.DeleteAsset(matPath);
            bool see = pm.kind == "alpha";
            var mat = new Material(see ? alphaShader : shader) { name = key + "_Plush_" + pm.kind };
            if (see && pm.tint != null && pm.tint.Length == 4) mat.SetColor("_TintColor", new Color(pm.tint[0], pm.tint[1], pm.tint[2], pm.tint[3]));
            mat.SetTexture("_MainTex", tex);
            if (pm.shadow != null && pm.shadow.Length == 4) mat.SetColor("_ShadowColor", new Color(pm.shadow[0], pm.shadow[1], pm.shadow[2], 1));
            if (pm.rim != null && pm.rim.Length == 4) mat.SetColor("_RimColor", new Color(pm.rim[0], pm.rim[1], pm.rim[2], 1));
            AssetDatabase.CreateAsset(mat, matPath);
            mats[k] = mat;
        }

        float len = d.bmax[2] - d.bmin[2];
        float cz = (d.bmax[2] + d.bmin[2]) * 0.5f;
        float ms = PlushLength / len / PlushSmolScale;      // mesh scale inside Smol
        var smol = new GameObject("Smol");
        smol.transform.SetParent(root.transform, false);
        smol.transform.localPosition = Vector3.zero;
        smol.transform.localScale = Vector3.one * PlushSmolScale;
        var rig = new GameObject("Rig").transform;
        rig.SetParent(smol.transform, false);
        rig.localScale = Vector3.one * ms;
        rig.localPosition = new Vector3(0, 0, -cz * ms);
        var bt = new Transform[d.bones.Length];
        var bind = new Matrix4x4[d.bones.Length];
        for (int b = 0; b < bt.Length; b++)
        {
            var pb = d.bones[b];
            bt[b] = new GameObject(pb.name).transform;
            var pos = new Vector3(pb.pos[0], pb.pos[1], pb.pos[2]);
            bt[b].SetParent(pb.parent < 0 ? rig : bt[pb.parent], false);
            var ppos = pb.parent < 0 ? Vector3.zero : new Vector3(d.bones[pb.parent].pos[0], d.bones[pb.parent].pos[1], d.bones[pb.parent].pos[2]);
            bt[b].localPosition = pos - ppos;
            bind[b] = Matrix4x4.Translate(-pos);      // bones carry no rotation in the bind pose
        }
        var bws = new BoneWeight[nv];
        for (int i = 0; i < nv; i++)
        {
            int b0 = d.bi[2 * i], b1 = d.bi[2 * i + 1];
            float w0 = d.bw[2 * i], w1 = d.bw[2 * i + 1];
            if (b0 == b1) { w0 += w1; w1 = 0; }
            bws[i] = new BoneWeight { boneIndex0 = b0, weight0 = w0, boneIndex1 = w1 > 0 ? b1 : 0, weight1 = w1 };
        }
        mesh.boneWeights = bws;
        mesh.bindposes = bind;
        EditorUtility.SetDirty(mesh);
        var mgo = new GameObject("Mesh");
        mgo.transform.SetParent(smol.transform, false);
        mgo.transform.localScale = Vector3.one * ms;
        mgo.transform.localPosition = new Vector3(0, 0, -cz * ms);
        var smr = mgo.AddComponent<SkinnedMeshRenderer>();
        smr.sharedMesh = mesh; smr.bones = bt; smr.rootBone = bt[0]; smr.sharedMaterials = mats;
        smr.updateWhenOffscreen = false;
        smr.localBounds = new Bounds(new Vector3(0, 1.0f, 0), new Vector3(4.5f, 3.5f, 5f));
        var eye = new GameObject("SmolEyePosition").transform;
        eye.SetParent(smol.transform, false);
        eye.localPosition = new Vector3(0, d.eye[1] * ms, (d.eye[2] - cz) * ms);
        smol.SetActive(false);
        Debug.Log("LLIMPORT plush " + key + " tris=" + (mesh.triangles.Length / 3) + " scale=" + (ms * PlushSmolScale).ToString("0.000")
                  + " eyeY=" + (d.eye[1] * ms * PlushSmolScale).ToString("0.00") + "m");
    }

    public static void BuildAll()
    {
        Shared();
        foreach (var d in Directory.GetDirectories(ImportDir).OrderBy(x => x))
            if (File.Exists(Path.Combine(d, "model.bin"))) ImportModel(Path.GetFileName(d));
        string roster = Path.Combine(ImportDir, "roster.json");
        if (File.Exists(roster)) { File.Copy(roster, Path.Combine(ProjectDir, Root + "/roster.json"), true); }
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
        BundleOnly();
    }

    public static void BundleOnly()
    {
        BundleSet(null);
    }

    // LL_KEYS = file with one prefab key per line: import ONLY those and bundle ONLY those outfits (plus Shared,
    // controllers, shaders); LL_ROSTER = the roster.json that goes into that bundle. Used to rebuild an older
    // release (e.g. the 117-outfit 1.0.4) from a project that already holds more outfits.
    public static void BuildKeys()
    {
        var keys = new HashSet<string>(File.ReadAllLines(Environment.GetEnvironmentVariable("LL_KEYS"))
            .Select(s => s.Trim()).Where(s => s.Length > 0));
        Shared();
        int n = 0;
        foreach (var key in keys.OrderBy(x => x))
        {
            ImportModel(key);
            if (++n % 20 == 0) { AssetDatabase.SaveAssets(); EditorUtility.UnloadUnusedAssetsImmediate(true); GC.Collect(); }
        }
        File.Copy(Environment.GetEnvironmentVariable("LL_ROSTER"), Path.Combine(ProjectDir, Root + "/roster.json"), true);
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
        EditorUtility.UnloadUnusedAssetsImmediate(true);
        GC.Collect();
        BundleSet(keys);
    }

    static bool InSet(string p, HashSet<string> keys)
    {
        if (keys == null) return true;
        var parts = p.Substring(Root.Length + 1).Split('/');
        if (parts.Length > 1 && parts[0] == "previews")
        {
            string b = Path.GetFileNameWithoutExtension(parts[1]);
            foreach (var suf in new[] { "ChibiTalk", "Chibi" }) if (b.EndsWith(suf) && keys.Contains(b.Substring(0, b.Length - suf.Length))) return true;
            return keys.Contains(b);
        }
        if (parts.Length > 1 && File.Exists(Path.Combine(ImportDir, parts[0], "model.bin"))) return keys.Contains(parts[0]);
        return true;
    }

    static void BundleSet(HashSet<string> keys)
    {
        var guids = AssetDatabase.FindAssets("", new[] { Root });
        var paths = guids.Select(AssetDatabase.GUIDToAssetPath).Where(p => !AssetDatabase.IsValidFolder(p))
            .Where(p => p.EndsWith(".prefab") || p.EndsWith(".controller") || p.EndsWith(".json") || p.Contains("/previews/") || p.EndsWith(".shader"))
            .Where(p => InSet(p, keys))
            .Distinct().ToArray();
        var build = new AssetBundleBuild { assetBundleName = BundleName, assetNames = paths };
        string outDir = Path.Combine(ProjectDir, "Bundles");
        Directory.CreateDirectory(outDir);
        var man = BuildPipeline.BuildAssetBundles(outDir, new[] { build }, BuildAssetBundleOptions.ChunkBasedCompression, BuildTarget.StandaloneWindows64);
        if (man == null) throw new Exception("bundle build failed");
        Debug.Log("LLIMPORT bundle built: " + Path.Combine(outDir, BundleName) + " assets=" + paths.Length);
    }
}
