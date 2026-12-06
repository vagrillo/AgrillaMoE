// AgrillaMoE v1.0.0 — server di inferenza dedicato a Qwen3.6-35B-A3B (GGUF Unsloth)
//
// Costruito sul fork llama.cpp "moe-expansion" (github.com/vagrillo/llama.cpp,
// branch moe-expansion): collega llama-server-impl e aggiunge:
//
//   1. selezione interattiva del modello quantizzato Unsloth;
//      se nessun modello è già scaricato propone il default in base alla VRAM
//      della GPU, altrimenti sceglie l'utente tra i modelli presenti;
//   2. download automatico via CLI `hf` (huggingface_hub) se il file manca;
//   3. profilo MoE-expansion di default del benchmark RUN1209
//      (Qwen3.6-35B-A3B Q8_0: GPQA-Diamond 84.34% exp vs 81.82% native):
//      --moe-experts 16 --moe-expert-threshold 0.8
//      --moe-expert-layer-start 25 --moe-expert-layer-end 39;
//   4. bind di default su 127.0.0.1:8071 e apertura automatica del browser
//      appena il server è in ascolto.
//
// Tutte le impostazioni iniettate lo sono solo se l'utente non le ha già
// passate: ogni flag di llama-server resta pienamente utilizzabile.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include <filesystem>
namespace fs = std::filesystem;

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #include <shellapi.h>
    #include <io.h>
    #define agrilla_popen  _popen
    #define agrilla_pclose _pclose
    #define agrilla_isatty _isatty
    #define agrilla_fileno _fileno
#else
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <sys/socket.h>
    #include <unistd.h>
    #define agrilla_popen  popen
    #define agrilla_pclose pclose
    #define agrilla_isatty isatty
    #define agrilla_fileno fileno
#endif

// entry point del server, fornito da llama-server-impl (tools/server/server.cpp)
int llama_server(int argc, char ** argv);

// liquid expansion / layer looping: only the header-only parts (index names, band struct)
#include "agrilla-moe-ext.h"

#define AGRILLA_VERSION      "1.1.0"
#define AGRILLA_DEFAULT_HOST "127.0.0.1"
#define AGRILLA_DEFAULT_PORT "8071"
#define AGRILLA_HF_REPO      "unsloth/Qwen3.6-35B-A3B-GGUF"

static const char * AGRILLA_BANNER =
    "    _                    _      _  __  __  _   _ ___ \n"
    "   / \\   __ _  ___ _ __ | |    / \\|  \\/  |/ / | |_ _|\n"
    "  / _ \\ / _` |/ _ \\ '_ \\| |   / _ \\ |\\/| | || | || | \n"
    " / ___ \\ (_| |  __/ | | | |  / ___ \\ |  | | || | || | \n"
    "/_/   \\_\\__, |\\___|_| |_|_| /_/   \\_\\_|  |_| \\_/|___|\n"
    "        |___/  dedicated Qwen3.6-35B-A3B inference server\n";

namespace agrilla {

// ---------------------------------------------------------------- utility --

static std::string trim(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static std::string to_lower(const std::string & s) {
    std::string r = s;
    for (char & c : r) c = (char) std::tolower((unsigned char) c);
    return r;
}

static std::string human_gb(unsigned long long bytes) {
    char buf[32];
    snprintf(buf, sizeof buf, "%.1f GB", (double) bytes / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

static bool env_flag_on(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) return false;
    std::string s = to_lower(v);
    return s == "1" || s == "y" || s == "yes" || s == "true" || s == "on";
}

static bool have_flag(int argc, char ** argv, std::initializer_list<const char *> names) {
    // riconosce sia "--flag value" sia "--flag=value"
    for (int i = 1; i < argc; ++i) {
        std::string t = argv[i];
        for (const char * n : names) {
            std::string nm(n);
            if (t == nm || t.rfind(nm + "=", 0) == 0) return true;
        }
    }
    return false;
}

// come have_flag ma sulla lista di argomenti gia' processata (evita doppie
// iniezioni quando una modalita' come --agrilla-streaming ha gia' aggiunto un flag)
static bool args_has(const std::vector<std::string> & args, std::initializer_list<const char *> names) {
    for (const auto & t : args)
        for (const char * n : names) {
            std::string nm(n);
            if (t == nm || t.rfind(nm + "=", 0) == 0) return true;
        }
    return false;
}

static std::string get_flag_value(int argc, char ** argv, std::initializer_list<const char *> names,
                                  const std::string & fallback) {
    for (int i = 1; i < argc; ++i) {
        std::string t = argv[i];
        for (const char * n : names) {
            std::string nm(n);
            if (t == nm && i + 1 < argc) return argv[i + 1];
            if (t.rfind(nm + "=", 0) == 0) return t.substr(nm.size() + 1);
        }
    }
    return fallback;
}

// ------------------------------------------------------------- GPU / VRAM --

struct gpu_info {
    std::string name = "sconosciuta";
    long        vram_mib = 0;   // 0 = non rilevata
};

static gpu_info detect_gpu() {
    gpu_info gi;
    const char * q = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits";
#ifdef _WIN32
    std::string cmd = std::string(q) + " 2>nul";
#else
    std::string cmd = std::string(q) + " 2>/dev/null";
#endif
    FILE * p = agrilla_popen(cmd.c_str(), "r");
    if (!p) return gi;
    char line[512];
    while (fgets(line, sizeof line, p)) {
        std::string l = trim(line);
        size_t comma = l.find(',');
        if (comma == std::string::npos) continue;
        std::string name = trim(l.substr(0, comma));
        long        mib  = strtol(trim(l.substr(comma + 1)).c_str(), nullptr, 10);
        if (mib > gi.vram_mib) {          // multi-GPU: prende la piu' grande
            gi.vram_mib = mib;
            gi.name     = name;
        }
    }
    agrilla_pclose(p);
    return gi;
}

// --------------------------------------------------- catalogo quant Unsloth --

struct quant_entry {
    const char * label;    // nome corto per il menu
    const char * file;     // nome file esatto su unsloth/Qwen3.6-35B-A3B-GGUF
    double       gb;       // dimensione approssimativa
    const char * note;     // nota opzionale
};

// catalogo di unsloth/Qwen3.6-35B-A3B-GGUF (rilevato 2026-10), ordinato per dimensione
static const std::vector<quant_entry> k_catalog = {
    {"UD-IQ1_M",    "Qwen3.6-35B-A3B-UD-IQ1_M.gguf",     9.4,  ""},
    {"UD-IQ2_XXS",  "Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf",  10.0,  ""},
    {"UD-IQ2_M",    "Qwen3.6-35B-A3B-UD-IQ2_M.gguf",    10.7,  ""},
    {"UD-Q2_K_XL",  "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf",  11.4,  "usato nel benchmark 2-bit (GPQA-D 76.26%)"},
    {"UD-IQ3_XXS",  "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",  12.3,  ""},
    {"UD-IQ3_S",    "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",    12.7,  ""},
    {"UD-Q3_K_S",   "Qwen3.6-35B-A3B-UD-Q3_K_S.gguf",   14.3,  ""},
    {"UD-Q3_K_M",   "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",   15.5,  ""},
    {"UD-Q3_K_XL",  "Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf",  15.7,  ""},
    {"UD-IQ4_XS",   "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",   16.5,  ""},
    {"UD-IQ4_NL",   "Qwen3.6-35B-A3B-UD-IQ4_NL.gguf",   16.8,  ""},
    {"UD-IQ4_NL_XL","Qwen3.6-35B-A3B-UD-IQ4_NL_XL.gguf",18.2,  ""},
    {"UD-Q4_K_S",   "Qwen3.6-35B-A3B-UD-Q4_K_S.gguf",   19.5,  ""},
    {"MXFP4_MOE",   "Qwen3.6-35B-A3B-MXFP4_MOE.gguf",   20.2,  "quant nativo MXFP4"},
    {"UD-Q4_K_M",   "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",   20.6,  ""},
    {"UD-Q4_K_XL",  "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",  20.8,  ""},
    {"UD-Q5_K_S",   "Qwen3.6-35B-A3B-UD-Q5_K_S.gguf",   23.2,  ""},
    {"UD-Q5_K_M",   "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf",   24.6,  ""},
    {"UD-Q5_K_XL",  "Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",  24.8,  ""},
    {"UD-Q6_K",     "Qwen3.6-35B-A3B-UD-Q6_K.gguf",     27.3,  ""},
    {"UD-Q6_K_XL",  "Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf",  29.7,  ""},
    {"Q8_0",        "Qwen3.6-35B-A3B-Q8_0.gguf",        34.4,  "riferimento benchmark RUN1209: GPQA-D 84.34% (exp) vs 81.82% (native)"},
    {"UD-Q8_K_XL",  "Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf",  35.8,  ""},
};

static unsigned long long gb_to_bytes(double gb) {
    return (unsigned long long) (gb * 1024.0 * 1024.0 * 1024.0);
}

// ------------------------------------------------- modalita' streaming ------

// Variant "streaming" (ispirata a DS4 di antirez): i pesi restano su disco e
// arrivano via mmap; la cache del filesystem fa da staging in RAM e la VRAM
// tiene solo attenzione/KV (--cpu-moe + -ngl). Questo thread legge il file in
// sequenza continua per portare in cache le pagine dei tensore/layer che il
// modello tocchera' prossimi: il layout GGUF e' sequenziale per layer, quindi
// leggere avanti = anticipare i layer successivi. Gli esperti effettivamente
// calcolati restano solo quelli scelti dal router (mul_mat_id non tocca le
// righe degli altri) — la "selezione statistica" la fa gia' il routing del
// modello, qui anticipiamo il caricamento di cio' che sta' arrivando.
static void prefetch_model_loop(const std::string & path) {
    std::vector<char> buf(1 << 20);   // 1 MiB per lettura
    for (;;) {                        // ciclo: i layer si riattraversano a ogni token
#ifdef _WIN32
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (f == INVALID_HANDLE_VALUE) return;
        DWORD rd = 0;
        while (ReadFile(f, buf.data(), (DWORD) buf.size(), &rd, nullptr) && rd > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));   // ~500 MB/s
        }
        CloseHandle(f);
#else
        FILE * f = fopen(path.c_str(), "rb");
        if (!f) return;
        while (fread(buf.data(), 1, buf.size(), f) > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        fclose(f);
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

// ----------------------------------------------- lettura metadati GGUF ------

// Legge gli header GGUF (solo sezione chiavi/valori, all'inizio del file) per
// capire se il modello e' un MoE e su quanti livelli: il profilo di espansione
// va iniettato solo sui MoE, perche' il fork rifiuta i modelli densi
// ("moe expert expansion: model is not MoE"). Host little-endian (x86/ARM LE).
static bool gguf_probe_moe(const std::string & path, int64_t & expert_count,
                           int64_t & expert_used, int64_t & block_count,
                           std::string & arch_out, int64_t & nextn_layers, bool & hybrid_attn) {
    expert_count = 0; expert_used = 0; block_count = 0; arch_out.clear();
    nextn_layers = 0; hybrid_attn = false;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = false;
    do {
        auto rd_u32 = [&](uint32_t & v) { return fread(&v, 4, 1, f) == 1; };
        auto rd_u64 = [&](uint64_t & v) { return fread(&v, 8, 1, f) == 1; };
        auto rd_str = [&](std::string & s) -> bool {
            uint64_t n;
            if (!rd_u64(n) || n > 65536) return false;
            s.resize((size_t) n);
            return n == 0 || fread(&s[0], 1, (size_t) n, f) == (size_t) n;
        };
        // ritorna 1 = letto, 0 = eof/errore, -1 = tipo non scalare (va saltato a parte)
        auto rd_scalar = [&](int type, int64_t & out) -> int {
            uint8_t b8; uint16_t b16; uint32_t b32; uint64_t b64; float f32; double f64;
            switch (type) {
                case 0:  if (fread(&b8,  1, 1, f) != 1) return 0; out = b8;            return 1;
                case 1:  if (fread(&b8,  1, 1, f) != 1) return 0; out = (int8_t) b8;   return 1;
                case 2:  if (fread(&b16, 2, 1, f) != 1) return 0; out = b16;           return 1;
                case 3:  if (fread(&b16, 2, 1, f) != 1) return 0; out = (int16_t) b16; return 1;
                case 4:  if (fread(&b32, 4, 1, f) != 1) return 0; out = b32;           return 1;
                case 5:  if (fread(&b32, 4, 1, f) != 1) return 0; out = (int32_t) b32; return 1;
                case 6:  if (fread(&f32, 4, 1, f) != 1) return 0; out = (int64_t) f32; return 1;
                case 7:  if (fread(&b8,  1, 1, f) != 1) return 0; out = b8 ? 1 : 0;    return 1;
                case 10:
                case 11: if (fread(&b64, 8, 1, f) != 1) return 0; out = (int64_t) b64; return 1;
                case 12: if (fread(&f64, 8, 1, f) != 1) return 0; out = (int64_t) f64; return 1;
                default: return -1;    // 8 = string, 9 = array
            }
        };
        std::function<bool(int)> skip_value = [&](int type) -> bool {
            if (type == 8) {                                   // stringa
                uint64_t n;
                if (!rd_u64(n)) return false;
                return fseek(f, (long) n, SEEK_CUR) == 0;
            }
            if (type == 9) {                                   // array
                uint32_t t; uint64_t n;
                if (!rd_u32(t) || !rd_u64(n)) return false;
                for (uint64_t i = 0; i < n; ++i)
                    if (!skip_value((int) t)) return false;
                return true;
            }
            int64_t v;
            return rd_scalar(type, v) == 1;
        };
        uint32_t magic = 0, version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!rd_u32(magic) || !rd_u32(version) || !rd_u64(n_tensors) || !rd_u64(n_kv)) break;
        if (magic != 0x46554747u) break;                       // "GGUF" little-endian
        for (uint64_t i = 0; i < n_kv; ++i) {
            uint64_t klen;
            if (!rd_u64(klen) || klen == 0 || klen > 4096) break;
            std::string key(klen, '\0');
            if (fread(&key[0], 1, klen, f) != klen) { klen = (uint64_t) -1; break; }
            uint32_t vt;
            if (!rd_u32(vt)) break;
            auto ends = [&](const char * suffix) {
                std::string s(suffix);
                return key.size() >= s.size() && key.compare(key.size() - s.size(), s.size(), s) == 0;
            };
            bool want_arch    = key == "general.architecture";
            // top-K nativo: ".expert_used_count" (standard GGUF) or ".expert_count_used"
            // (per-layer array of the heterogeneous models: the MAX is taken below)
            bool want_used    = !want_arch && (ends(".expert_count_used") || ends(".expert_used_count"));
            bool want_count   = !want_arch && !want_used && ends(".expert_count");
            bool want_blocks  = !want_arch && !want_used && !want_count && ends(".block_count");
            bool want_nextn   = !want_arch && !want_used && !want_count && !want_blocks && ends(".nextn_predict_layers");
            // architetture ibride (linear + full attention): full_attention_interval
            // (regola d'intervallo, es. Qwen4/Qwen3.6) o attention.rec_layers esplicito
            bool want_hybrid  = !want_arch && !want_used && !want_count && !want_blocks && !want_nextn &&
                                (ends(".full_attention_interval") || ends(".attention.rec_layers"));
            if (want_arch) {
                if (vt == 8) { if (!rd_str(arch_out)) break; }
                else if (!skip_value((int) vt)) break;
                continue;
            }
            if (want_hybrid) {
                hybrid_attn = true;
                if (!skip_value((int) vt)) break;
                continue;
            }
            if (want_used || want_count || want_blocks || want_nextn) {
                if (vt == 9) {
                    // array per-layer (modelli eterogenei): tiene il MAX
                    uint32_t et; uint64_t n;
                    if (!rd_u32(et) || !rd_u64(n)) break;
                    int64_t mx = -1; bool bad = false;
                    for (uint64_t j = 0; j < n && !bad; ++j) {
                        int64_t v = 0;
                        int r = rd_scalar((int) et, v);
                        if (r == 0) { bad = true; break; }
                        if (r == -1) { bad = true; break; }
                        if (v > mx) mx = v;
                    }
                    if (bad) break;
                    if (want_used)  expert_used  = mx;
                    else if (want_count) expert_count = mx;
                    else if (want_nextn) nextn_layers = mx;
                    else                 block_count  = mx;
                    continue;
                }
                int64_t v = 0;
                int r = rd_scalar((int) vt, v);
                if (r == 0) break;
                if (r == -1) { if (!skip_value((int) vt)) break; continue; }
                if      (want_used)   expert_used  = v;
                else if (want_count)  expert_count = v;
                else if (want_nextn)  nextn_layers = v;
                else                  block_count  = v;
            } else if (!skip_value((int) vt)) {
                break;
            }
        }
        ok = true;
    } while (false);
    fclose(f);
    return ok;
}

// ------------------------------------------------------------- modelli dir --

static std::vector<std::string> model_dirs(const std::string & extra_dir) {
    std::vector<std::string> dirs;
    if (!extra_dir.empty()) dirs.push_back(extra_dir);
    const char * sep;
#ifdef _WIN32
    const char * home = std::getenv("USERPROFILE");
    sep = ";";
#else
    const char * home = std::getenv("HOME");
    sep = ":";
#endif
    const char * env = std::getenv("AGRILLA_MODELS_DIR");
    if (env && *env) {
        std::string list(env), item;
        size_t pos = 0;
        while ((pos = list.find(sep)) != std::string::npos) {
            item = trim(list.substr(0, pos));
            if (!item.empty()) dirs.push_back(item);
            list.erase(0, pos + 1);
        }
        item = trim(list);
        if (!item.empty()) dirs.push_back(item);
    }
    if (home && *home) dirs.push_back(std::string(home) + "/models");
    dirs.push_back("models");
#ifdef _WIN32
    dirs.push_back("C:\\models");
#else
    dirs.push_back("/mnt/c/models");
#endif
    // dedup, mantieni l'ordine
    std::vector<std::string> out;
    for (auto & d : dirs) {
        std::error_code ec;
        auto abs = fs::absolute(fs::path(d), ec).string();
        if (std::find(out.begin(), out.end(), abs) == out.end()) out.push_back(abs);
    }
    return out;
}

struct local_model {
    std::string          path;
    std::string          name;
    unsigned long long   bytes;
};

static std::vector<local_model> scan_local_models(const std::vector<std::string> & dirs) {
    std::vector<local_model> out;
    for (const auto & d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code ec2;
            auto p = it->path();
            if (!fs::is_regular_file(p, ec2) || to_lower(p.extension().string()) != ".gguf") continue;
            std::string n  = p.filename().string();
            std::string lo = to_lower(n);
            if (lo.find("qwen") == std::string::npos || lo.find("35b") == std::string::npos) continue;
            unsigned long long sz = fs::file_size(p, ec2);
            if (ec2) sz = 0;
            out.push_back({p.string(), n, sz});
        }
    }
    std::sort(out.begin(), out.end(), [](const local_model & a, const local_model & b) {
        return a.bytes < b.bytes;
    });
    return out;
}

// ---------------------------------------------------- proposta in base VRAM --

// budget caricabile in VRAM: ~92% della memoria (margine per KV cache e overhead)
static unsigned long long vram_budget(const gpu_info & gi) {
    if (gi.vram_mib <= 0) return 0;
    return (unsigned long long) gi.vram_mib * 1024ULL * 1024ULL * 92ULL / 100ULL;
}

// indice del quant consigliato: il piu' grande che entra in VRAM;
// se nessuno entra, il piu' piccolo (offload CPU parziale).
// vram non rilevata -> UD-Q3_K_XL (punto medio del catalogo).
static int suggest_catalog_index(const gpu_info & gi) {
    unsigned long long budget = vram_budget(gi);
    if (budget == 0) {
        for (size_t i = 0; i < k_catalog.size(); ++i)
            if (std::string(k_catalog[i].label) == "UD-Q3_K_XL") return (int) i;
        return 0;
    }
    int best = 0;
    for (size_t i = 0; i < k_catalog.size(); ++i) {
        if (gb_to_bytes(k_catalog[i].gb) <= budget) best = (int) i;
    }
    return best;
}

static int suggest_local_index(const std::vector<local_model> & locals, const gpu_info & gi) {
    unsigned long long budget = vram_budget(gi);
    if (budget == 0) return (int) locals.size() - 1;
    int best = 0;
    for (size_t i = 0; i < locals.size(); ++i)
        if (locals[i].bytes <= budget) best = (int) i;
    return best;
}

// ---------------------------------------------------------------- download --

static bool command_exists(const char * cmd) {
#ifdef _WIN32
    std::string c = std::string("where ") + cmd + " >nul 2>nul";
#else
    std::string c = std::string("command -v ") + cmd + " >/dev/null 2>&1";
#endif
    return std::system(c.c_str()) == 0;
}

static std::string download_dir(const std::vector<std::string> & dirs) {
    for (const auto & d : dirs) {
        std::error_code ec;
        if (fs::is_directory(d, ec)) return d;
    }
    // la prima voce e' la cartella esplicita (--models-dir): creala e usala
    if (!dirs.empty()) {
        std::error_code ec;
        if (fs::create_directories(dirs[0], ec) || fs::is_directory(dirs[0], ec)) return dirs[0];
    }
    // crea la prima tra $HOME/models
    for (const auto & d : dirs) {
        if (d.find("models") == std::string::npos) continue;
        std::error_code ec;
        if (fs::create_directories(d, ec) || fs::is_directory(d, ec)) return d;
    }
    return ".";
}

static std::string download_model(const quant_entry & q, const std::string & dir, bool assume_yes) {
    std::string target = (fs::path(dir) / q.file).string();
    std::error_code ec;
    if (fs::exists(target, ec)) {
        printf("[AgrillaMoE] %s e' gia' presente in cache: %s\n", q.file, target.c_str());
        return target;
    }
    if (!assume_yes) {
        printf("Scarico %s (~%.1f GB) da %s in\n  %s ? [s/N] ", q.file, q.gb, AGRILLA_HF_REPO, dir.c_str());
        fflush(stdout);
        char buf[64];
        if (!fgets(buf, sizeof buf, stdin)) return "";
        std::string a = to_lower(trim(buf));
        if (a != "s" && a != "si" && a != "y" && a != "yes") return "";
    }
    const char * cli = command_exists("hf") ? "hf" : (command_exists("huggingface-cli") ? "huggingface-cli" : nullptr);
    if (!cli) {
        printf("[AgrillaMoE] ERRORE: nessuna CLI huggingface trovata (hf / huggingface-cli).\n"
               "  Installala con:  pip install -U huggingface_hub\n"
               "  oppure scarica a mano:\n"
               "  hf download %s \"%s\" --local-dir \"%s\"\n", AGRILLA_HF_REPO, q.file, dir.c_str());
        return "";
    }
    printf("[AgrillaMoE] download in corso (%s download %s \"%s\" --local-dir \"%s\")...\n",
           cli, AGRILLA_HF_REPO, q.file, dir.c_str());
    fflush(stdout);
    std::string cmd = std::string(cli) + " download " + AGRILLA_HF_REPO + " \"" + q.file +
                      "\" --local-dir \"" + dir + "\"";
    if (std::system(cmd.c_str()) != 0) {
        printf("[AgrillaMoE] ERRORE: download non riuscito.\n");
        return "";
    }
    if (!fs::exists(target, ec)) {
        printf("[AgrillaMoE] ERRORE: il file %s non risulta presente dopo il download.\n", target.c_str());
        return "";
    }
    printf("[AgrillaMoE] download completato: %s\n", target.c_str());
    return target;
}

// ------------------------------------------------------------------- input --

static std::string prompt_line(const char * prompt) {
    fputs(prompt, stdout);
    fflush(stdout);
    char buf[512];
    if (!fgets(buf, sizeof buf, stdin)) return "";
    return trim(buf);
}

static int parse_choice(const std::string & s, int lo, int hi) {
    if (s.empty()) return -1;
    char * end = nullptr;
    long v = strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0') return -2;              // non numerico
    if (v < lo || v > hi) return -1;
    return (int) v;
}

// ------------------------------------------------------------ selezione ------

struct selection_result {
    std::string path;   // "" = annullato
    bool        cancelled = false;
};

static void print_header(const gpu_info & gi) {
    printf("%s", AGRILLA_BANNER);
    printf("versione %s | server dedicato Qwen3.6-35B-A3B (GGUF Unsloth: %s)\n\n", AGRILLA_VERSION, AGRILLA_HF_REPO);
    if (gi.vram_mib > 0)
        printf("GPU rilevata: %s, %ld MiB VRAM (budget modellino consigliato <= %s)\n",
               gi.name.c_str(), gi.vram_mib, human_gb(vram_budget(gi)).c_str());
    else
        printf("GPU non rilevata (nvidia-smi assente): proposta di default UD-Q3_K_XL\n");
    printf("Profilo MoE-expansion di default (Q8_0): esperti 20, soglia 0.80, livelli 25-39, decay 0.50, renorm auto\n");
    printf("Contesto di default 142768 (~140k) su 4 slot (35840/slot); temperatura, reasoning e gli altri parametri\nsi passano con i flag di llama-server (--temp, --reasoning-budget N, --reasoning off, --top-p, ...)\n");
    printf("GPU con poca VRAM? Avvia con --agrilla-streaming: esperti streamati da disco via mmap (solo quelli\ninstradati dal router vengono calcolati), attenzione/KV su GPU e prefetch dei layer successivi in RAM\n\n");
    fflush(stdout);
}

static selection_result select_model(const std::string & extra_dir, bool assume_yes) {
    selection_result res;
    auto dirs   = model_dirs(extra_dir);
    auto locals = scan_local_models(dirs);
    gpu_info gi = detect_gpu();
    print_header(gi);

    bool interactive = agrilla_isatty(agrilla_fileno(stdin)) != 0;

    printf("Cartelle modelli cercate:\n");
    for (const auto & d : dirs) printf("  - %s\n", d.c_str());
    printf("\n");

    // ---- nessun modello locale: proposta in base alla VRAM + download ----
    if (locals.empty()) {
        int sug = suggest_catalog_index(gi);
        printf("Nessun modello Qwen3.6-35B-A3B gia' scaricato.\n");
        printf("Cartella di download: %s (cambiala con --models-dir <percorso>)\n", download_dir(dirs).c_str());
        printf("Quant disponibili su %s:\n\n", AGRILLA_HF_REPO);
        for (size_t i = 0; i < k_catalog.size(); ++i) {
            const auto & q = k_catalog[i];
            std::string tag = (int) i == sug ? "  <== consigliato per la tua VRAM" : "";
            std::string warn;
            if ((int) i == sug && gi.vram_mib > 0 && gb_to_bytes(q.gb) > vram_budget(gi))
                warn = "  [non entra in VRAM: offload CPU parziale]";
            printf("  %2zu) %-14s ~%5.1f GB%s%s\n", i + 1, q.label, q.gb, tag.c_str(), warn.c_str());
            if (q.note[0]) printf("        %s\n", q.note);
        }
        printf("\n");
        if (!interactive) {
            const auto & q = k_catalog[sug];
            printf("[AgrillaMoE] modalita' non interattiva: nessun modello locale e download automatico non confermabile.\n"
                   "Consigliato per la tua GPU: %s (%s, ~%.1f GB).\n"
                   "Avvia in un terminale interattivo, oppure scaricalo con:\n"
                   "  hf download %s \"%s\" --local-dir <dir>\n"
                   "e riavvia, oppure passa -m <percorso/*.gguf> o --models-dir <cartella>.\n",
                   q.label, q.file, q.gb, AGRILLA_HF_REPO, q.file);
            res.cancelled = false;   // errore, non annullamento utente: exit code 1
            return res;
        }
        while (true) {
            std::string in = prompt_line("Quale quant scarico? [invio = consigliato, x = annulla]: ");
            if (in == "x" || in == "X") { res.cancelled = true; return res; }
            int c = parse_choice(in, 1, (int) k_catalog.size());
            if (c == -1 && in.empty()) c = sug + 1;               // invio -> consigliato
            if (c >= 1) {
                res.path = download_model(k_catalog[c - 1], download_dir(dirs), assume_yes);
                if (!res.path.empty()) return res;
                printf("\n");
                continue;
            }
            printf("Scelta non valida.\n");
        }
    }

    // ---- modelli locali presenti: sceglie l'utente ----
    int sug = suggest_local_index(locals, gi);
    printf("Modelli Qwen3.6-35B-A3B gia' scaricati:\n\n");
    for (size_t i = 0; i < locals.size(); ++i) {
        const auto & m = locals[i];
        std::string tag  = (int) i == sug ? "  <== consigliato per la tua VRAM" : "";
        std::string warn = m.bytes > vram_budget(gi) && gi.vram_mib > 0 ? "  [supera la VRAM: offload CPU parziale]" : "";
        printf("  %2zu) %s  (%s)%s%s\n", i + 1, m.name.c_str(), human_gb(m.bytes).c_str(), tag.c_str(), warn.c_str());
    }
    printf("\n");
    if (!interactive) {
        // scelta automatica non interattiva: best fit
        res.path = locals[sug].path;
        printf("[AgrillaMoE] modalita' non interattiva: uso il best-fit per la VRAM -> %s\n", res.path.c_str());
        return res;
    }
    while (true) {
        std::string in = prompt_line("Quale modello avvio? [invio = consigliato, d = scarica altro quant, x = annulla]: ");
        if (in == "x" || in == "X") { res.cancelled = true; return res; }
        if (in == "d" || in == "D") {
            int sugc = suggest_catalog_index(gi);
            printf("\nQuant disponibili su %s:\n\n", AGRILLA_HF_REPO);
            for (size_t i = 0; i < k_catalog.size(); ++i) {
                const auto & q = k_catalog[i];
                std::string tag = (int) i == sugc ? "  <== consigliato per la tua VRAM" : "";
                printf("  %2zu) %-14s ~%5.1f GB%s\n", i + 1, q.label, q.gb, tag.c_str());
                if (q.note[0]) printf("        %s\n", q.note);
            }
            printf("\n");
            std::string in2 = prompt_line("Quale quant scarico? [invio = consigliato, x = torna indietro]: ");
            if (in2 == "x" || in2 == "X" || in2.empty()) { printf("\n"); continue; }
            int c = parse_choice(in2, 1, (int) k_catalog.size());
            if (c >= 1) {
                res.path = download_model(k_catalog[c - 1], download_dir(dirs), assume_yes);
                if (!res.path.empty()) return res;
                printf("\n");
            }
            continue;
        }
        int c = parse_choice(in, 1, (int) locals.size());
        if (c == -1 && in.empty()) c = sug + 1;
        if (c >= 1) {
            res.path = locals[c - 1].path;
            return res;
        }
        printf("Scelta non valida.\n");
    }
}

// ----------------------------------------------------------------- browser --

static bool tcp_probe(const std::string & host, int port) {
#ifdef _WIN32
    static bool wsa_ok = []() {
        WSADATA d;
        return WSAStartup(MAKEWORD(2, 2), &d) == 0;
    }();
    if (!wsa_ok) return false;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    BOOL ok = false;
#else
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return false;
    bool ok = false;
#endif
    sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1) {
        ok = (connect(s, (sockaddr *) &addr, sizeof addr) == 0);
    }
#ifdef _WIN32
    closesocket(s);
#else
    close(s);
#endif
    return ok;
}

static void open_browser(const std::string & url) {
#ifdef _WIN32
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
    // in WSL wslview apre il browser Windows; altrimenti i soliti launcher Linux
    for (const char * cmd : {"wslview", "xdg-open", "sensible-browser"}) {
        std::string probe = std::string("command -v ") + cmd + " >/dev/null 2>&1";
        if (std::system(probe.c_str()) == 0) {
            std::string run = std::string(cmd) + " '" + url + "' >/dev/null 2>&1 &";
            std::system(run.c_str());
            return;
        }
    }
#endif
}

static void wait_server_and_open(std::string host, int port) {
    if (host == "0.0.0.0" || host == "::" || host.empty()) host = "127.0.0.1";
    std::string url = "http://" + host + ":" + std::to_string(port);
    // attesa fino a 30 minuti (il caricamento di un 35B puo' essere lento)
    for (int i = 0; i < 60 * 30 * 2; ++i) {
        if (tcp_probe(host, port)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            open_browser(url);
            printf("[AgrillaMoE] browser aperto su %s\n", url.c_str());
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    printf("[AgrillaMoE] timeout attesa server, browser non aperto (%s)\n", url.c_str());
}

} // namespace agrilla

// ---------------------------------------------------------------- MoE ext --
// Liquid expansion (--moe-liquid*) and layer looping (--moe-loop*): AgrillaMoE
// flags translated into the environment variables read by the fork overlay
// (moe-ext/agrilla-moe-ext.cpp). Everything is validated here, against the model
// geometry, before the server starts.

using agrilla::trim;
using agrilla::have_flag;
using agrilla::get_flag_value;
using agrilla::gguf_probe_moe;

static void put_env(const char * name, const std::string & value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

static std::string fmt_f(float v) {
    char buf[32];
    snprintf(buf, sizeof buf, "%g", (double) v);
    return buf;
}

// "S-E[,S-E...]": inclusive 0-based layer ranges (E = -1: last layer)
static bool parse_layer_ranges(const std::string & spec, std::vector<std::pair<int, int>> & out) {
    size_t pos = 0;
    while (true) {
        const size_t nxt = spec.find(',', pos);
        const std::string item = trim(spec.substr(pos, nxt == std::string::npos ? std::string::npos : nxt - pos));
        int s = 0, e = -1;
        if (item.empty() || sscanf(item.c_str(), "%d-%d", &s, &e) != 2 || s < 0 || (e < s && e != -1)) {
            return false;
        }
        out.emplace_back(s, e);
        if (nxt == std::string::npos) break;
        pos = nxt + 1;
    }
    return true;
}

// rules file of the liquid expansion (same schema as AgrimlxO):
//   {"index": "tail_rel", "bands": [{"start": 2, "end": 13, "perp_t": 0.8, "perp_next": 0.7, "top_e": 10}, ...]}
//   ("layers": [start, end] is accepted for start/end, "threshold" for perp_t)
static bool load_liquid_rules(const std::string & path, std::vector<agrilla::agrilla_liquid_band> & bands,
                              agrilla::agrilla_liquid_index & index, std::string & err) {
    std::ifstream in(path);
    if (!in) {
        err = "file non leggibile";
        return false;
    }
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        err = "non e' un oggetto JSON valido";
        return false;
    }
    const auto it = j.find("index");
    if (it != j.end()) {
        if (!it->is_string() || !agrilla::agrilla_moe_liquid_parse_index(it->get<std::string>(), index)) {
            err = "indice sconosciuto '" + it->dump() + "' (tail_rel, tail, entropy, kept_entropy, eff)";
            return false;
        }
    }
    const auto bi = j.find("bands");
    if (bi == j.end() || !bi->is_array() || bi->empty()) {
        err = "'bands' mancante o vuoto";
        return false;
    }
    size_t i = 0;
    for (const auto & b : *bi) {
        const std::string tag = "banda " + std::to_string(i);
        if (!b.is_object()) {
            err = tag + ": non e' un oggetto";
            return false;
        }
        agrilla::agrilla_liquid_band band;
        const auto layers = b.find("layers");
        const auto is_int = [](const nlohmann::json & v) { return v.is_number_integer(); };
        if (layers != b.end()) {
            if (!layers->is_array() || layers->size() != 2 || !is_int((*layers)[0]) || !is_int((*layers)[1])) {
                err = tag + ": 'layers' deve essere [start, end]";
                return false;
            }
            band.start = (*layers)[0].get<int>();
            band.end   = (*layers)[1].get<int>();
        } else {
            const auto s = b.find("start");
            const auto e = b.find("end");
            if (s == b.end() || e == b.end() || !is_int(*s) || !is_int(*e)) {
                err = tag + ": servono 'start' ed 'end' (oppure 'layers')";
                return false;
            }
            band.start = s->get<int>();
            band.end   = e->get<int>();
        }
        const auto num = [&](const char * key, const char * alias, float & out, bool required) -> bool {
            const auto k = b.find(key);
            const auto a = alias ? b.find(alias) : b.end();
            if (k == b.end() && a == b.end()) {
                if (required) {
                    err = tag + ": manca '" + std::string(key) + "'";
                    return false;
                }
                return true;
            }
            const nlohmann::json & v = k != b.end() ? *k : *a;
            if (!v.is_number()) {
                err = tag + ": '" + std::string(key) + "' deve essere un numero";
                return false;
            }
            out = v.get<float>();
            return true;
        };
        if (!num("perp_t", "threshold", band.perp_t, false)) return false;
        band.perp_next = band.perp_t;
        if (!num("perp_next", nullptr, band.perp_next, false)) return false;
        const auto te = b.find("top_e");
        if (te == b.end() || !te->is_number_integer()) {
            err = tag + ": serve 'top_e' (intero)";
            return false;
        }
        band.top_e = te->get<int>();
        bands.push_back(band);
        ++i;
    }
    return true;
}

// bands inside the layer range, no overlap, thresholds in [0, 1], topE in [K, expert_count]
static bool validate_liquid_bands(const std::vector<agrilla::agrilla_liquid_band> & bands,
                                  int64_t n_layer, int64_t k, int64_t n_expert, std::string & err) {
    std::vector<int> owner((size_t) n_layer, -1);
    for (size_t i = 0; i < bands.size(); ++i) {
        const auto & b = bands[i];
        const std::string tag = "banda " + std::to_string(b.start) + "-" + std::to_string(b.end);
        if (b.start < 0 || b.end < b.start || b.end >= (int) n_layer) {
            err = tag + " fuori dal range dei layer [0, " + std::to_string(n_layer - 1) + "]";
            return false;
        }
        for (int l = b.start; l <= b.end; ++l) {
            if (owner[(size_t) l] >= 0) {
                err = "layer " + std::to_string(l) + " coperto da piu' di una banda";
                return false;
            }
            owner[(size_t) l] = (int) i;
        }
        if (b.perp_t < 0.0f || b.perp_t > 1.0f || b.perp_next < 0.0f || b.perp_next > 1.0f) {
            err = tag + ": le soglie devono stare in [0, 1]";
            return false;
        }
        if (b.top_e < (int) k || b.top_e > (int) n_expert) {
            err = tag + ": top_e " + std::to_string(b.top_e) + " fuori da [" + std::to_string(k) +
                  ", " + std::to_string(n_expert) + "] (top-K nativo, expert_count)";
            return false;
        }
    }
    return true;
}

// false = invalid request (the reason has been printed); `summary` describes what was configured
static bool setup_moe_ext(int argc, char ** argv, const std::string & model_path, std::string & summary) {
    using agrilla::agrilla_liquid_band;
    using agrilla::agrilla_liquid_index;
    using agrilla::AGRILLA_LIQUID_TAIL_REL;

    const bool f_liquid      = have_flag(argc, argv, {"--moe-liquid"});
    const bool f_liquid_file = have_flag(argc, argv, {"--moe-liquid-rules"});
    const bool f_liquid_idx  = have_flag(argc, argv, {"--moe-liquid-index"});
    const bool f_loop        = have_flag(argc, argv, {"--moe-loop"});
    const bool f_attn_filter = have_flag(argc, argv, {"--moe-attn-filter"});
    const bool f_no_prefill  = have_flag(argc, argv, {"--moe-no-prefill"});
    const bool any_liquid    = f_liquid || f_liquid_file || f_liquid_idx;
    if (!any_liquid && !f_loop && !f_attn_filter && !f_no_prefill) {
        return true;
    }

    // the liquid expansion replaces the static budget and the dynamic pruning
    if (any_liquid && have_flag(argc, argv, {
            "--moe-experts", "--q35-experts", "--moe-experts-add",
            "--moe-expert-threshold", "--q35-expert-threshold", "--moe-reduce"})) {
        printf("[AgrillaMoE] ERRORE: --moe-liquid e' mutuamente esclusivo con --moe-experts, --moe-experts-add,\n"
               "                     --moe-expert-threshold e --moe-reduce\n");
        return false;
    }
    if (f_loop && have_flag(argc, argv, {"--moe-reduce"})) {
        printf("[AgrillaMoE] ERRORE: --moe-loop e' mutuamente esclusivo con --moe-reduce\n");
        return false;
    }

    // both features need the model geometry
    int64_t ec = 0, eu = 0, bc = 0, nextn = 0;
    bool hybrid = false;
    std::string garch;
    if (model_path.empty() || !gguf_probe_moe(model_path, ec, eu, bc, garch, nextn, hybrid) || ec <= 0 || eu <= 0 || bc <= 0) {
        printf("[AgrillaMoE] ERRORE: --moe-liquid / --moe-loop / --moe-attn-filter richiedono un modello MoE\n"
               "                     (metadati expert_count / expert_count_used / block_count assenti in '%s')\n",
               model_path.c_str());
        return false;
    }
    // layer decoder effettivi: i blocchi nextn/MTP (es. il blk.40 di Qwen4-35B-A3B)
    // non entrano nel grafo decoder, quindi bande e range si validano contro bc-nextn
    const int64_t bc_eff = std::max<int64_t>(1, bc - nextn);

    // --moe-attn-filter: restringe l'espansione (statica, liquid e looping) ai soli
    // layer con attention full o linear; richiede un modello ibrido
    if (f_attn_filter) {
        const std::string fv = agrilla::to_lower(agrilla::trim(get_flag_value(argc, argv, {"--moe-attn-filter"}, "")));
        if (fv != "full" && fv != "linear" && fv != "all") {
            printf("[AgrillaMoE] ERRORE: --moe-attn-filter deve essere full, linear o all (trovato '%s')\n", fv.c_str());
            return false;
        }
        if (fv != "all" && !hybrid) {
            printf("[AgrillaMoE] ERRORE: --moe-attn-filter %s richiede un modello ibrido con layer di attention\n"
                   "                     linear e full (arch '%s' non lo espone: nessun metadato full_attention_interval/rec_layers)\n",
                   fv.c_str(), garch.c_str());
            return false;
        }
        put_env("LLAMA_MOE_ATTN_FILTER", fv);
        const std::string add = "filtro attention: layer " + fv + " only";
        summary = summary.empty() ? add : summary + " + " + add;
    }

    // --moe-no-prefill: espansione in pausa durante il prefill (solo prompt);
    // l'espansione si applica alla sola generazione
    if (f_no_prefill) {
        put_env("LLAMA_MOE_NO_PREFILL", "1");
        const std::string add = "prefill senza espansione (routing nativo top-K sul prompt)";
        summary = summary.empty() ? add : summary + " + " + add;
    }

    // knobs shared with the static expansion
    const bool        no_decay    = have_flag(argc, argv, {"--moe-no-expert-decay", "--q35-no-expert-decay"});
    const bool        decay_given = have_flag(argc, argv, {"--moe-expert-decay-end"});
    const std::string decay_v     = get_flag_value(argc, argv, {"--moe-expert-decay-end"}, "");

    if (any_liquid) {
        std::vector<agrilla_liquid_band> bands;
        agrilla_liquid_index index = AGRILLA_LIQUID_TAIL_REL;
        if (f_liquid_file) {
            const std::string rf = get_flag_value(argc, argv, {"--moe-liquid-rules"}, "");
            std::string err;
            if (!load_liquid_rules(rf, bands, index, err)) {
                printf("[AgrillaMoE] ERRORE: regole liquid '%s': %s\n", rf.c_str(), err.c_str());
                return false;
            }
        } else {
            // regole di partenza delle note (Qwen3.6 / Qwen4 35B-A3B: 40 layer decoder,
            // top-8 di 256 esperti, ibridi 30 linear + 10 full attention ogni 4 layer)
            bands = { { 2, 13, 0.80f, 0.70f, 10 }, { 14, 27, 0.60f, 0.60f, 12 }, { 28, 39, 0.50f, 0.50f, 20 } };
        }
        if (f_liquid_idx) {
            const std::string n = get_flag_value(argc, argv, {"--moe-liquid-index"}, "");
            if (!agrilla::agrilla_moe_liquid_parse_index(n, index)) {
                printf("[AgrillaMoE] ERRORE: indice liquid sconosciuto '%s' (tail_rel, tail, entropy, kept_entropy, eff)\n", n.c_str());
                return false;
            }
        }
        std::string err;
        if (!validate_liquid_bands(bands, bc_eff, eu, ec, err)) {
            printf("[AgrillaMoE] ERRORE: regole liquid non valide per questo modello (%lld layer, top-%lld di %lld esperti): %s\n",
                   (long long) bc_eff, (long long) eu, (long long) ec, err.c_str());
            return false;
        }
        if (have_flag(argc, argv, {"--moe-expert-layer-start", "--moe-expert-layer-end"})) {
            printf("[AgrillaMoE] attenzione: con --moe-liquid i layer sono decisi dalle bande, --moe-expert-layer-start/end ignorati\n");
        }

        put_env("LLAMA_MOE_LIQUID", "1");
        put_env("LLAMA_MOE_LIQUID_INDEX", agrilla::agrilla_moe_liquid_index_name(index));
        std::string enc;
        for (size_t i = 0; i < bands.size(); ++i) {
            const auto & b = bands[i];
            enc += (i ? "," : "") + std::to_string(b.start) + "-" + std::to_string(b.end) + ":" +
                   fmt_f(b.perp_t) + ":" + fmt_f(b.perp_next) + ":" + std::to_string(b.top_e);
        }
        put_env("LLAMA_MOE_LIQUID_BANDS", enc);
        if (decay_given) put_env("LLAMA_MOE_LIQUID_DECAY_END", decay_v);
        if (no_decay)    put_env("LLAMA_MOE_LIQUID_NO_DECAY", "1");
        put_env("LLAMA_MOE_LIQUID_RENORM", get_flag_value(argc, argv, {"--moe-expert-renorm"}, "auto"));

        summary = "liquid expansion: indice " + std::string(agrilla::agrilla_moe_liquid_index_name(index)) +
                  ", " + std::to_string(bands.size()) + " bande " + enc;
    }

    if (f_loop) {
        // layer looping in standby (2026-12): sul reasoning multi-step difficile
        // (sweep HMMT 30x2, budget 16k) le soglie non calibrate collassano
        // l'accuratezza a 13-17% contro l'80% dello stock, con 10-12/30 risposte
        // cap-troncate e +33% token. Parcheggiato finché non arrivano soglie
        // calibrate o un cap ai turni; AGRILLA_ALLOW_LOOP=1 riattiva per esperimenti.
        if (!agrilla::env_flag_on("AGRILLA_ALLOW_LOOP")) {
            printf("[AgrillaMoE] ERRORE: --moe-loop e' in standby: sui reasoning difficili (HMMT, 30 problemi x 2 config)\n"
                   "                     le soglie non calibrate collassano l'accuratezza a 13-17%% (stock: 80%%), con\n"
                   "                     10-12/30 risposte troncate e +33%% token. Riattiva con AGRILLA_ALLOW_LOOP=1\n"
                   "                     (solo per esperimenti di calibrazione).\n");
            return false;
        }
        const std::string n_s = get_flag_value(argc, argv, {"--moe-loop"}, "");
        const int n = atoi(n_s.c_str());
        if (n < 1 || n > 32) {
            printf("[AgrillaMoE] ERRORE: --moe-loop N deve stare in [1, 32] (trovato '%s')\n", n_s.c_str());
            return false;
        }
        const std::string layers = get_flag_value(argc, argv, {"--moe-loop-layers"}, "0--1");
        std::vector<std::pair<int, int>> ranges;
        if (!parse_layer_ranges(layers, ranges)) {
            printf("[AgrillaMoE] ERRORE: --moe-loop-layers non valido '%s' (atteso S-E o S-E,S-E...: es. 25-39)\n", layers.c_str());
            return false;
        }
        for (const auto & r : ranges) {
            if (r.first >= (int) bc_eff || (r.second >= 0 && r.second >= (int) bc_eff)) {
                printf("[AgrillaMoE] ERRORE: --moe-loop-layers '%s' oltre l'ultimo layer del modello (%lld)\n",
                       layers.c_str(), (long long) (bc_eff - 1));
                return false;
            }
        }
        agrilla_liquid_index index = AGRILLA_LIQUID_TAIL_REL;
        const std::string idx_s = get_flag_value(argc, argv, {"--moe-loop-index"}, "tail_rel");
        if (!agrilla::agrilla_moe_liquid_parse_index(idx_s, index)) {
            printf("[AgrillaMoE] ERRORE: indice dello looping sconosciuto '%s' (tail_rel, tail, entropy, kept_entropy, eff)\n", idx_s.c_str());
            return false;
        }
        const bool t0_given = have_flag(argc, argv, {"--moe-loop-threshold"});
        const bool tn_given = have_flag(argc, argv, {"--moe-loop-threshold-next"});
        const float t0 = atof(get_flag_value(argc, argv, {"--moe-loop-threshold"}, "0.5").c_str());
        const float tn = atof(get_flag_value(argc, argv, {"--moe-loop-threshold-next"}, fmt_f(t0)).c_str());
        if (t0 < 0.0f || t0 > 1.0f || tn < 0.0f || tn > 1.0f) {
            printf("[AgrillaMoE] ERRORE: le soglie del looping devono stare in [0, 1] (--moe-loop-threshold %g, --moe-loop-threshold-next %g)\n",
                   (double) t0, (double) tn);
            return false;
        }
        (void) t0_given;
        (void) tn_given;

        put_env("LLAMA_MOE_LOOP", std::to_string(n));
        put_env("LLAMA_MOE_LOOP_LAYERS", layers);
        put_env("LLAMA_MOE_LOOP_INDEX", agrilla::agrilla_moe_liquid_index_name(index));
        put_env("LLAMA_MOE_LOOP_T0", fmt_f(t0));
        put_env("LLAMA_MOE_LOOP_TNEXT", fmt_f(tn));
        const bool loop_decay = decay_given && !no_decay;
        if (loop_decay) put_env("LLAMA_MOE_LOOP_DECAY_END", decay_v);

        if (!summary.empty()) summary += " + ";
        summary += "layer looping: max " + std::to_string(n) + " ripetizioni del blocco esperti su layer " + layers +
                   ", turni da perplexity del router (" + idx_s + ": > " + fmt_f(t0) + " al primo, > " + fmt_f(tn) + " ai successivi)" +
                   (loop_decay ? ", ripetizioni con decay 0.99.." + decay_v : ", ripetizioni a peso pieno");
    }

    return true;
}

// -------------------------------------------------------------------- main --

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif
    using namespace agrilla;

    const bool opt_browser_on = !env_flag_on("AGRILLA_NO_BROWSER") &&
                                !have_flag(argc, argv, {"--no-browser", "--agrilla-no-browser"});
    const bool opt_moe_on     = !env_flag_on("AGRILLA_NO_MOE_EXPANSION") &&
                                !have_flag(argc, argv, {"--no-moe-expansion", "--agrilla-no-moe-expansion"});
    const bool opt_assume_yes = env_flag_on("AGRILLA_YES") ||
                                have_flag(argc, argv, {"--agrilla-yes"});
    bool opt_streaming       = env_flag_on("AGRILLA_STREAMING") ||
                                have_flag(argc, argv, {"--agrilla-streaming"});
    const bool opt_no_autostream = env_flag_on("AGRILLA_NO_AUTOSTREAM") ||
                                   have_flag(argc, argv, {"--agrilla-no-autostream"});
    // streaming GPU (stile DS4): TUTTI i layer su GPU, memoria unificata CUDA +
    // paging WDDM che sposta i pesi RAM<->VRAM al bisogno; il prefetch disco->RAM
    // alimenta il paging. La GPU esegue tutto (esperti inclusi).
    bool opt_gpu_streaming = env_flag_on("AGRILLA_GPU_STREAMING") ||
                             have_flag(argc, argv, {"--agrilla-gpu-streaming"});
    // chunked decode con predizione (stile DS4): richiede memoria unificata
    const bool opt_chunk_predict = env_flag_on("AGRILLA_CHUNK_PREDICT") ||
                                   have_flag(argc, argv, {"--agrilla-chunk-predict"});

    // moe-reduce: potatura dinamica del routing (inverso dell'expansion):
    // --moe-reduce X  → mantieni solo gli esperti con peso >= X * peso(top-1)
    // --moe-reduce-layers S-E → range di layer (default: tutti)
    const bool opt_reduce      = env_flag_on("LLAMA_MOE_REDUCE") ||
                                 have_flag(argc, argv, {"--moe-reduce"});
    float opt_reduce_f = [](){ const char * e = getenv("LLAMA_MOE_REDUCE"); return e ? atof(e) : 0.0f; }();
    if (have_flag(argc, argv, {"--moe-reduce"})) {
        std::string rv = get_flag_value(argc, argv, {"--moe-reduce"}, "");
        if (!rv.empty()) opt_reduce_f = (float) atof(rv.c_str());
    }
    if (opt_reduce && opt_reduce_f > 0.0f) {
        if (have_flag(argc, argv, {"--moe-reduce-layers"})) {
            std::string lr = get_flag_value(argc, argv, {"--moe-reduce-layers"}, "0--1");
            int s_ = 0, e_ = -1;
            if (sscanf(lr.c_str(), "%d-%d", &s_, &e_) == 2) {
#ifdef _WIN32
                _putenv_s("LLAMA_MOE_REDUCE_START", std::to_string(s_).c_str());
                _putenv_s("LLAMA_MOE_REDUCE_END",   std::to_string(e_).c_str());
#else
                setenv("LLAMA_MOE_REDUCE_START", std::to_string(s_).c_str(), 1);
                setenv("LLAMA_MOE_REDUCE_END",   std::to_string(e_).c_str(), 1);
#endif
            }
        }
        char b[64];
        snprintf(b, sizeof b, "%g", (double) opt_reduce_f);
#ifdef _WIN32
        _putenv_s("LLAMA_MOE_REDUCE", b);
#else
        setenv("LLAMA_MOE_REDUCE", b, 1);
#endif
    }

    // flag custom AgrillaMoE: consumati qui, tolti da quanto passato a llama_server
    std::string extra_dir = get_flag_value(argc, argv, {"--agrilla-models-dir", "--models-dir"}, "");
    bool list_only        = have_flag(argc, argv, {"--agrilla-list-models"});

    std::vector<std::string> clean;
    for (int i = 1; i < argc; ++i) {
        std::string t = argv[i];
        if (t == "--no-browser" || t == "--agrilla-no-browser" ||
            t == "--no-moe-expansion" || t == "--agrilla-no-moe-expansion" ||
            t == "--agrilla-yes" || t == "--agrilla-list-models" ||
            t == "--agrilla-streaming" || t == "--agrilla-no-autostream" ||
            t == "--agrilla-gpu-streaming" || t == "--agrilla-chunk-predict") {
            continue;
        }
        if (t == "--agrilla-models-dir" || t == "--models-dir" ||
            t.rfind("--moe-reduce=", 0) == 0 || t.rfind("--moe-reduce-layers=", 0) == 0) { continue; }
        if (t == "--moe-reduce" || t == "--moe-reduce-layers") { ++i; continue; }   // salta anche il valore
        // liquid expansion / layer looping: tradotti in env-var da setup_moe_ext()
        if (t.rfind("--moe-liquid", 0) == 0 || t.rfind("--moe-loop", 0) == 0) {
            if (t != "--moe-liquid" && t.find('=') == std::string::npos) { ++i; }   // salta anche il valore
            continue;
        }
        if (t == "--moe-attn-filter" || t.rfind("--moe-attn-filter=", 0) == 0) {
            if (t == "--moe-attn-filter") { ++i; }   // salta anche il valore
            continue;
        }
        // prefill pause: tradotto in env-var da setup_moe_ext(), non per il server
        if (t == "--moe-no-prefill") {
            continue;
        }
        clean.push_back(t);
    }

    if (list_only) {
        gpu_info gi = detect_gpu();
        print_header(gi);
        auto dirs   = model_dirs(extra_dir);
        auto locals = scan_local_models(dirs);
        printf("Modelli locali:\n");
        for (size_t i = 0; i < locals.size(); ++i)
            printf("  %2zu) %s  (%s)\n", i + 1, locals[i].path.c_str(), human_gb(locals[i].bytes).c_str());
        if (locals.empty()) printf("  (nessuno)\n");
        int sug = suggest_catalog_index(gi);
        printf("\nConsigliato per la VRAM rilevata: %s (~%.1f GB)\n", k_catalog[sug].label, k_catalog[sug].gb);
        return 0;
    }

    // fast path: --help/--version passano dritti al server, senza menu ne' default
    if (have_flag(argc, argv, {"-h", "--help", "--version"})) {
        std::vector<char *> hargv;
        hargv.push_back(argv[0]);
        for (auto & s : clean) hargv.push_back(const_cast<char *>(s.c_str()));
        return llama_server((int) hargv.size(), hargv.data());
    }

    // ---- modello: -m vince; altrimenti selezione interattiva ----
    std::string selected_model;
    bool model_flag_removed = false;
    {
        // guardia: "-m" senza percorso (es. "-m -c 128000") prendeva il flag
        // successivo come modello; un file inesistente arrivava fino al server
        std::string m_val = get_flag_value(argc, argv, {"-m", "--model"}, "");
        std::error_code ec;
        if (!m_val.empty() && m_val[0] == '-') {
            printf("[AgrillaMoE] attenzione: -m senza percorso valido (trovato '%s'): apro il menu di selezione\n", m_val.c_str());
            fflush(stdout);
            std::vector<std::string> fixed;
            for (size_t i = 0; i < clean.size(); ++i) {
                const std::string & t = clean[i];
                if (t == "-m" || t == "--model") { ++i; continue; }
                if (t.rfind("--model=", 0) == 0 || t.rfind("-m=", 0) == 0) continue;
                fixed.push_back(t);
            }
            clean = fixed;
            model_flag_removed = true;
        } else if (!m_val.empty() && !fs::exists(m_val, ec)) {
            printf("[AgrillaMoE] ERRORE: modello non trovato: %s\n", m_val.c_str());
            return 1;
        }
    }
    if (!have_flag(argc, argv, {"-m", "--model"}) || model_flag_removed) {
        selection_result sel = select_model(extra_dir, opt_assume_yes);
        if (sel.cancelled || sel.path.empty()) {
            printf("[AgrillaMoE] nessun modello selezionato, esco.\n");
            return sel.cancelled ? 0 : 1;
        }
        selected_model = sel.path;
        clean.push_back("-m");
        clean.push_back(sel.path);
    }

    // ---- profilo MoE-expansion del benchmark RUN1209 (Q8_0) ----
    // Iniettato solo se l'utente non ha passato flag moe-* / q35-* e solo se
    // il modello e' davvero un MoE: il fork rifiuta i modelli densi
    // ("moe expert expansion: model is not MoE"), e con top-K nativo >= 20
    // il profilo lo poterebbe potare invece di espandere.
    std::string mp = get_flag_value(argc, argv, {"-m", "--model"}, "");
    if (mp.empty()) mp = selected_model;
    std::string moe_summary = "configurazione utente";
    if (!opt_moe_on) {
        moe_summary = "disattivata (--no-moe-expansion)";
    } else if (!have_flag(argc, argv, {
            "--moe-experts", "--q35-experts", "--moe-experts-add",
            "--moe-expert-threshold", "--q35-expert-threshold",
            "--moe-expert-decay-end", "--moe-no-expert-decay", "--q35-no-expert-decay",
            "--moe-expert-renorm", "--moe-expert-layer-start", "--moe-expert-layer-end",
            "--moe-liquid", "--moe-liquid-rules", "--moe-liquid-index",
            "--moe-loop", "--moe-loop-layers", "--moe-loop-index", "--moe-loop-threshold", "--moe-loop-threshold-next"})) {
        int64_t ec = 0, eu = 0, bc = 0, nextn = 0;
        bool hybrid = false;
        std::string garch;
        bool readable = !mp.empty() && gguf_probe_moe(mp, ec, eu, bc, garch, nextn, hybrid);
        // layer decoder effettivi (i blocchi nextn/MTP non entrano nel grafo decoder)
        const int64_t bc_eff = readable ? std::max<int64_t>(1, bc - nextn) : 0;
        if (!readable) {
            printf("[AgrillaMoE] metadati GGUF non leggibili (%s): MoE-expansion non iniettata\n", mp.c_str());
            moe_summary = "non iniettata (GGUF non leggibile)";
        } else if (ec <= 0) {
            printf("[AgrillaMoE] modello non-MoE (expert_count assente): MoE-expansion non iniettata\n");
            moe_summary = "non iniettata (modello non-MoE)";
        } else if (eu >= 20) {
            printf("[AgrillaMoE] MoE con top-K nativo %lld >= 20: il profilo lo poterebbe potare, non iniettato\n",
                   (long long) eu);
            moe_summary = "non iniettata (top-K nativo >= 20)";
        } else if (garch == "nemotron_h_moe") {
            // Nemotron 3.5 Bolt (74B-A9B): 88 layer ibridi mamba/MoE, pool
            // LatentMoE condiviso, top-9 nativo per-layer → espansione
            // conservativa e12 (9->12, +33%) sull'ultimo quarto dei layer
            for (const char * a : {"--moe-experts", "12",
                                   "--moe-expert-threshold", "0.8",
                                   "--moe-expert-layer-start", "60",
                                   "--moe-expert-layer-end", "87"}) {
                clean.push_back(a);
            }
            moe_summary = "esperti 12, soglia 0.80, livelli 60-87 (Nemotron 3.5 Bolt: pool 496, top-9)";
        } else if (bc_eff == 40 && ec == 64 && eu == 4) {
            // firma LFM2.5-24B-A2B: 40 livelli, 64 esperti, top-4 (prima della
            // firma Qwen3.6, che condivide bc=40 — l'e20 del 35B non e' calibrato
            // per un top-4 da 2B attivi: raddoppio conservativo 4->8, stessa
            // soglia e stesso range di livelli tardivi)
            for (const char * a : {"--moe-experts", "8",
                                   "--moe-expert-threshold", "0.8",
                                   "--moe-expert-layer-start", "25",
                                   "--moe-expert-layer-end", "39"}) {
                clean.push_back(a);
            }
            moe_summary = "esperti 8, soglia 0.80, livelli 25-39 (LFM2.5-24B-A2B: 64 esperti, top-4)";
        } else if (garch == "qwen4exp" || garch == "qwen4_moe") {
            // Qwen4-35B-A3B (arch qwen4exp): 40 layer decoder (41 blocchi GGUF, il
            // blk.40 e' il nextn/MTP), tutti MoE con 256 esperti top-8 e router
            // softmax, ibrido 30 linear + 10 full attention ogni 4 layer.
            // Stessa geometria di Qwen3.6-35B-A3B -> stesso profilo del benchmark;
            // espansione statica e liquid valide anche solo sui layer full attention
            // con --moe-attn-filter full
            for (const char * a : {"--moe-experts", "20",
                                   "--moe-expert-threshold", "0.8",
                                   "--moe-expert-layer-start", "3",
                                   "--moe-expert-layer-end", "39"}) {
                clean.push_back(a);
            }
            moe_summary = "esperti 20, soglia 0.80, livelli 3-39 (Qwen4-35B-A3B: 256 esperti, top-8, ibrido 30 linear + 10 full) [variante A]";
        } else if (bc_eff == 40) {
            // firma di Qwen3.6-35B-A3B: 40 livelli -> profilo completo del benchmark
            for (const char * a : {"--moe-experts", "20",
                                   "--moe-expert-threshold", "0.8",
                                   "--moe-expert-layer-start", "25",
                                   "--moe-expert-layer-end", "39"}) {
                clean.push_back(a);
            }
            moe_summary = "esperti 20, soglia 0.80, livelli 25-39 (40 livelli)";
        } else {
            // altro MoE: espansione base senza il range di livelli calibrato sul 35B
            for (const char * a : {"--moe-experts", "20",
                                   "--moe-expert-threshold", "0.8"}) {
                clean.push_back(a);
            }
            moe_summary = "esperti 20, soglia 0.80 (MoE a " + std::to_string(bc_eff) +
                          " livelli: range 25-39 del 35B non applicato)";
        }
    }

    // ---- liquid expansion / layer looping: flag AgrillaMoE -> env del modulo moe-ext
    {
        std::string moe_ext_summary;
        if (!setup_moe_ext(argc, argv, mp, moe_ext_summary)) {
            return 1;
        }
        if (!moe_ext_summary.empty()) {
            // keep the static-expansion profile in brackets when one is in force
            // (a static profile on other layers, or one that could not be injected)
            const bool keep = opt_moe_on && moe_summary != "configurazione utente";
            moe_summary = moe_ext_summary + (keep ? " [" + moe_summary + "]" : "");
        }
    }

    // ---- modalita' streaming (stile DS4): pesi esperti via mmap da disco,
    //      attenzione/KV su GPU, prefetch sequenziale dei layer in RAM ----
    // Se il modello non entra in VRAM e l'utente non ha scelto un placement
    // esplicito, la attiviamo da sole: lo split a strati di default su GPU
    // piccole e' il regime peggiore (ping-pong CPU<->GPU a ogni layer,
    // misurato 4x piu' lento dello streaming sulla GTX 1050 4GB).
    if (!opt_streaming && !opt_no_autostream && !mp.empty()) {
        const bool user_placement = have_flag(argc, argv, {
            "-ngl", "--gpu-layers", "--n-gpu-layers",
            "-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe",
            "-ot", "--override-tensor"});
        if (!user_placement) {
            gpu_info gi = detect_gpu();
            unsigned long long budget = vram_budget(gi);
            std::error_code ec;
            unsigned long long msize = fs::exists(mp, ec) ? fs::file_size(mp, ec) : 0;
            if (budget > 0 && msize > budget + budget / 8) {
                printf("[AgrillaMoE] il modello (%s) supera la VRAM (%s): attivo la modalita' streaming\n"
                       "                     (attenzione/KV su GPU, esperti via mmap da disco; su GPU piccole e' ~4x\n"
                       "                     piu' veloce dello split a strati). Per lo split classico: -ngl 99.\n",
                       human_gb(msize).c_str(), human_gb(budget).c_str());
                opt_streaming = true;
            }
        }
    }
    if (opt_chunk_predict && !mp.empty()) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1");
        _putenv_s("LLAMA_MOE_CHUNK_PREDICT", "1");
        _putenv_s("LLAMA_MOE_EXPERT_PREFETCH", "0");
#else
        setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1", 1);
        setenv("LLAMA_MOE_CHUNK_PREDICT", "1", 1);
        setenv("LLAMA_MOE_EXPERT_PREFETCH", "0", 1);
#endif
        if (!getenv("LLAMA_MOE_CHUNK_AFTER")) {
#ifdef _WIN32
            _putenv_s("LLAMA_MOE_CHUNK_AFTER", "26,29,32,35,38");
#else
            setenv("LLAMA_MOE_CHUNK_AFTER", "26,29,32,35,38", 1);
#endif
        }
        printf("[AgrillaMoE] chunk-predict: decode a blocchi stile DS4 — a ogni confine il\n"
               "                     routing reale viene letto e i candidati del blocco successivo\n"
               "                     vengono prefetchati in VRAM mentre il blocco corrente computa\n");
        fflush(stdout);
        opt_gpu_streaming = true;   // il chunk-predict usa la stessa base (UMA + fit off + ngl 99)
        opt_streaming = false;
    }
    if (opt_gpu_streaming && !mp.empty()) {
        // tutti i layer su GPU, niente fit automatico, memoria unificata:
        // il driver (WDDM su Windows / UMA su Linux) pagina i pesi RAM<->VRAM
        printf("[AgrillaMoE] gpu-streaming: tutti i layer su GPU con memoria unificata, il driver\n"
               "                     pagina i pesi RAM<->VRAM al bisogno (VRAM = finestra di esecuzione);\n"
               "                     prefetch disco->RAM attivo per alimentare il paging\n");
        fflush(stdout);
#ifdef _WIN32
        _putenv_s("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1");
#else
        setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1", 1);
#endif
        const std::initializer_list<const char *> fit_names  = {"-fit", "--fit"};
        const std::initializer_list<const char *> ngl_names2 = {"-ngl", "--gpu-layers", "--n-gpu-layers"};
        const std::initializer_list<const char *> cmoe_names = {"-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe", "-ot", "--override-tensor"};
        if (!have_flag(argc, argv, fit_names)  && !args_has(clean, fit_names))  { clean.push_back("--fit"); clean.push_back("off"); }
        if (!have_flag(argc, argv, ngl_names2) && !args_has(clean, ngl_names2)) { clean.push_back("-ngl");  clean.push_back("99"); }
        if (!have_flag(argc, argv, cmoe_names) && !args_has(clean, cmoe_names)) {
            printf("[AgrillaMoE] gpu-streaming: attenzione --cpu-moe/-ot espliciti disattivano il piping su GPU\n");
        }
        std::thread(prefetch_model_loop, mp).detach();
        opt_streaming = false;   // non iniettare il placement CPU della modalita' streaming
    }
    (void) opt_chunk_predict;
    if (opt_streaming) {
        const std::initializer_list<const char *> moe_placement = {
            "-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe", "-ot", "--override-tensor"};
        if (!have_flag(argc, argv, moe_placement) && !args_has(clean, moe_placement)) {
            clean.push_back("--cpu-moe");
        }
        const std::initializer_list<const char *> ngl_names = {"-ngl", "--gpu-layers", "--n-gpu-layers"};
        if (!have_flag(argc, argv, ngl_names) && !args_has(clean, ngl_names)) {
            clean.push_back("-ngl"); clean.push_back("99");
        }
        if (!mp.empty()) {
            printf("[AgrillaMoE] streaming: esperti su CPU via mmap da disco (calcolati solo quelli instradati),\n"
                   "                     attenzione/KV su GPU, prefetch sequenziale dei layer in RAM attivo\n");
            std::thread(prefetch_model_loop, mp).detach();
        }
    }

    // ---- reasoning budget (flag nativo --reasoning-budget N del fork):
    //      -1 illimitato (default), 0 chiude subito il pensiero, N>0 budget in token.
    //      Iniettabile anche con AGRILLA_REASONING_BUDGET se l'utente non lo passa.
    if (!have_flag(argc, argv, {"--reasoning-budget"})) {
        const char * rb = std::getenv("AGRILLA_REASONING_BUDGET");
        if (rb && *rb) {
            std::string v = trim(rb);
            bool valid = !v.empty() && (v == "-1" || v == "0" ||
                         (v[0] != '-' && v.find_first_not_of("0123456789") == std::string::npos));
            if (valid) { clean.push_back("--reasoning-budget"); clean.push_back(v); }
            else printf("[AgrillaMoE] AGRILLA_REASONING_BUDGET ignorata (valore non valido: '%s')\n", v.c_str());
        }
    }

    // ---- stato reasoning (--reasoning on|off|auto del fork; 'off' disabilita
    //      del tutto il pensiero). Iniettabile anche con AGRILLA_REASONING.
    if (!have_flag(argc, argv, {"--reasoning", "-rea"})) {
        const char * rs = std::getenv("AGRILLA_REASONING");
        if (rs && *rs) {
            std::string v = to_lower(trim(rs));
            if (v == "on" || v == "off" || v == "auto") { clean.push_back("--reasoning"); clean.push_back(v); }
            else printf("[AgrillaMoE] AGRILLA_REASONING ignorata (valori validi: on|off|auto)\n");
        }
    }

    // ---- template chat Qwen (usato in tutti i benchmark) ----
    if (!have_flag(argc, argv, {"--jinja", "--no-jinja"})) clean.push_back("--jinja");

    // ---- contesto e concorrenza di default come nei benchmark RUN1209/Q2:
    //      -c 142768 (~140k) con --parallel 4 -> 35840 token per slot.
    //      fit_params del fork riduce automaticamente il contesto se la VRAM
    //      non basta, quindi e' sicuro anche su GPU piccole.
    if (!have_flag(argc, argv, {"-c", "--ctx-size"}) && !args_has(clean, {"-c", "--ctx-size"})) {
        clean.push_back("-c");
        clean.push_back((opt_streaming || opt_gpu_streaming) ? "8192" : "142768");
    }
    if (!have_flag(argc, argv, {"-np", "--parallel"}) && !args_has(clean, {"-np", "--parallel"})) {
        clean.push_back("--parallel");
        clean.push_back((opt_streaming || opt_gpu_streaming) ? "1" : "4");
    }

    // ---- bind di default 127.0.0.1:8071 ----
    if (!have_flag(argc, argv, {"--host"})) { clean.push_back("--host"); clean.push_back(AGRILLA_DEFAULT_HOST); }
    if (!have_flag(argc, argv, {"--port"})) { clean.push_back("--port"); clean.push_back(AGRILLA_DEFAULT_PORT); }

    // ---- argv finale per llama_server ----
    std::vector<std::string> storage;
    storage.reserve(clean.size() + 1);
    storage.push_back(argv[0]);
    for (auto & s : clean) storage.push_back(s);
    std::vector<char *> fargv;
    fargv.reserve(storage.size());
    for (auto & s : storage) fargv.push_back(const_cast<char *>(s.c_str()));

    // host/port/contesto/concorrenza effettivi (dell'utente o i nostri) per il riepilogo
    std::string bhost = AGRILLA_DEFAULT_HOST;
    std::string bport = AGRILLA_DEFAULT_PORT;
    std::string bctx  = "142768";
    std::string bnp   = "4";
    std::string bbudget  = "-1";
    std::string breason  = "auto";
    for (size_t i = 1; i < storage.size(); ++i) {
        std::string t = storage[i];
        auto eat = [&](const char * name, std::string & out) {
            std::string nm(name);
            if (t == nm && i + 1 < storage.size()) { out = storage[i + 1]; return true; }
            if (t.rfind(nm + "=", 0) == 0) { out = t.substr(nm.size() + 1); return true; }
            return false;
        };
        if (eat("--host", bhost)) continue;
        if (eat("--port", bport)) continue;
        if (eat("-c", bctx)) continue;
        if (eat("--ctx-size", bctx)) continue;
        if (eat("-np", bnp)) continue;
        if (eat("--parallel", bnp)) continue;
        if (eat("--reasoning-budget", bbudget)) continue;
        if (eat("--reasoning", breason) || eat("-rea", breason)) { breason = to_lower(breason); continue; }
    }

    printf("[AgrillaMoE] avvio llama-server con:\n");
    printf("[AgrillaMoE]   MoE expansion : %s\n", moe_summary.c_str());
    {
        long long ctx_ll = atoll(bctx.c_str());
        long long np_ll  = atoll(bnp.c_str());
        printf("[AgrillaMoE]   contesto      : %s token, %s slot da ~%lld (ridotto in automatico se la VRAM non basta)\n",
               bctx.c_str(), bnp.c_str(), np_ll > 0 ? ctx_ll / np_ll : ctx_ll);
    }
    {
        long long rb = atoll(bbudget.c_str());
        if (breason == "off") {
            printf("[AgrillaMoE]   reasoning     : disattivato (--reasoning off)\n");
        } else {
            std::string stato = (breason == "on") ? "attivo (on)" : "attivo (auto: da template)";
            std::string bud   = (rb < 0)  ? "budget illimitato" :
                                (rb == 0) ? "budget 0 (pensiero chiuso subito)" :
                                            "budget " + bbudget + " token";
            printf("[AgrillaMoE]   reasoning     : %s, %s (--reasoning off per disabilitare il pensiero)\n",
                   stato.c_str(), bud.c_str());
        }
    }
    printf("[AgrillaMoE]   endpoint      : http://%s:%s\n", bhost.c_str(), bport.c_str());
    if (opt_chunk_predict) {
        printf("[AgrillaMoE]   streaming     : GPU + chunked predict (blocchi con lettura routing e prefetch candidati)\n");
    } else if (opt_gpu_streaming) {
        printf("[AgrillaMoE]   streaming     : GPU (tutti i layer su GPU, pesi paginati RAM<->VRAM dal driver, -ngl 99 --fit off)\n");
    } else if (opt_streaming) {
        printf("[AgrillaMoE]   streaming     : CPU (esperti mmap da disco, attenzione/KV su GPU, prefetch layer in RAM)\n");
    }
    printf("[AgrillaMoE]   browser       : %s\n", opt_browser_on ? "apertura automatica al ready" : "disattivato");
    printf("\n");
    fflush(stdout);

    if (opt_browser_on) {
        std::thread(wait_server_and_open, bhost, atoi(bport.c_str())).detach();
    }

    return llama_server((int) fargv.size(), fargv.data());
}
