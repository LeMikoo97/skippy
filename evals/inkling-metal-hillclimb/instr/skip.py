import sys
p=sys.argv[1]+'/ggml/src/ggml-metal/ggml-metal-ops.cpp'; s=open(p).read()
anchor='''    if (!ggml_metal_device_supports_op(ctx->dev, node)) {'''
inj='''    {
        static const char * gi_skip = getenv("GI_SKIP_OP");
        if (gi_skip && gi_skip[0]) {
            const char * d = ggml_op_name(node->op);
            const size_t L = strlen(d);
            for (const char * p = gi_skip; (p = strstr(p, d)) != nullptr; p += L) {
                const bool start = (p == gi_skip) || p[-1] == ',';
                const bool end   = p[L] == '\\0' || p[L] == ',';
                if (start && end) { return 1; }
            }
        }
    }
'''
assert anchor in s
s=s.replace(anchor, inj+anchor,1)
if '#include <cstring>' not in s: s='#include <cstring>\n'+s
open(p,'w').write(s); print("skip hook added")
s=open(p).read()
anchor='''        static const char * gi_skip = getenv("GI_SKIP_OP");'''
inj='''        static const char * gi_skipn = getenv("GI_SKIP_NAME");
        if (gi_skipn && gi_skipn[0]) {
            char buf[512]; snprintf(buf, sizeof buf, "%s", gi_skipn);
            for (char * tok = strtok(buf, ","); tok; tok = strtok(nullptr, ",")) {
                if (strstr(node->name, tok) == node->name) { return 1; }
            }
        }
'''
s=s.replace(anchor, inj+anchor,1); open(p,'w').write(s); print("name skip added")
