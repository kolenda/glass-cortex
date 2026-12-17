// Fixed, trusted test inputs only. Run tools/model.py before this program.
#include <stdint.h>
#ifdef _WIN32
#include <io.h>
#endif
#define TESTING
#include "../third_party/llama2.c/run.c"

static void print_array(float *v, int n) {
    putchar('[');
    for (int i=0; i<n; ++i) printf("%s%.9g", i ? "," : "", v[i]);
    putchar(']');
}

int main(void) {
    char *prompts[] = {"Once upon a time there was a little dog.",
                       "Once upon a time there was a little cat."};
    puts("[");
    for (int i=0; i<2; ++i) {
        Transformer model = {0};
        Tokenizer tokenizer = {0};
        build_transformer(&model, "public/models/stories260K/stories260K.bin");
        build_tokenizer(&tokenizer, "public/models/stories260K/tok512.bin", model.config.vocab_size);
        int ids[512], n=0;
        encode(&tokenizer, prompts[i], 1, 0, ids, &n);
        if (n < 1 || n > model.config.seq_len) return 1;
        printf("%s{\"prompt\":\"%s\",\"ids\":[", i ? ",\n" : "", prompts[i]);
        float *logits = NULL;
        for (int pos=0; pos<n; ++pos) {
            printf("%s%d", pos ? "," : "", ids[pos]);
            logits = forward(&model, ids[pos], pos);
        }
        printf("],\n\"logits\":");
        print_array(logits, model.config.vocab_size);
        printf(",\n\"last_layer_attention\":[");
        for (int h=0; h<model.config.n_heads; ++h) {
            if (h) printf(",\n");
            print_array(model.state.att + h * model.config.seq_len, n);
        }
        printf("]}");
        free_tokenizer(&tokenizer);
        free_transformer(&model);
    }
    puts("\n]");
    return 0;
}
