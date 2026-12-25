using UnityEditor; using UnityEngine;
public static class Smoke {
    public static void Run() {
        Debug.Log("SMOKE win64 supported=" + BuildPipeline.IsBuildTargetSupported(BuildTargetGroup.Standalone, BuildTarget.StandaloneWindows64) + " unity=" + Application.unityVersion);
    }
}
