#include <stdio.h>
#include <stdlib.h>

/*
 * 最小 C 示例：把 Python 开源算子库作为子进程调用，并读取其输出的 JSON。
 *
 * Windows + MSVC 编译方式：
 *   cl call_python_operator.c
 *
 * 从当前 c 目录运行：
 *   call_python_operator.exe
 */

int main(void) {
    /*
     * 统一调用格式：
     *   python operator_entry.py <算子名称> @<参数JSON文件>
     *
     * 这里调用的是 sklearn.kmeans，实际执行的是 scikit-learn 的 KMeans 算子。
     */
    const char *command =
        "python ..\\python\\operator_entry.py sklearn.kmeans @..\\examples\\sklearn_kmeans_params.json";

    FILE *pipe = _popen(command, "r");
    if (pipe == NULL) {
        fprintf(stderr, "Failed to start Python operator process.\\n");
        return 1;
    }

    char buffer[4096];
    while (fgets(buffer, sizeof(buffer), pipe) != NULL) {
        printf("%s", buffer);
    }

    int exitCode = _pclose(pipe);
    return exitCode == 0 ? 0 : 1;
}
