import asyncio, os, re, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.nrotest.build_nro import build, BASE
from py_modules.nro_loader import load_nro, find_code_pointers
from py_modules.a64_lifter import lift_arm64_text_to_c
from py_modules.compiler_pipeline import partition_functions_to_chunks, compile_chunks_to_shared_lib
RUNNER = ROOT / "native_runner" / "deck-recomp-runner"
INC = ROOT / "native_runner" / "include"


def run_c(src, opt="-O1", **bkw):
    img = load_nro(build(src, opt, **bkw), BASE)
    lifted = lift_arm64_text_to_c(img.code, BASE + 0x80, extra_starts=find_code_pointers(img))
    joined = "\n".join(lifted.c_functions)
    unh = re.findall(r"unhandled a64 0x\w+ @ 0x\w+", joined)
    assert not unh, unh
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "img.bin").write_bytes(bytes(img.image))
        chunks = partition_functions_to_chunks(lifted.c_functions, root / "chunks")
        so = asyncio.run(compile_chunks_to_shared_lib(chunk_files=chunks, cache_dir=root / "cache",
                         output_so=root / "libgame.so", include_dir=INC))
        env = dict(os.environ, RECOMPDECK_SOCK_PATH=str(root / "s.sock"), RECOMPDECK_BLACKBOX_PATH=str(root / "bb"))
        async def go():
            p = await asyncio.create_subprocess_exec(str(RUNNER), "--lib", str(so), "--load",
                    f"{root/'img.bin'}@{BASE:X}", env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                await asyncio.wait_for(p.communicate(), 10)
            except asyncio.TimeoutError:
                p.kill(); await p.wait(); return -999  # hang
            return p.returncode
        return asyncio.run(go())


class ClangNro(unittest.TestCase):
    def test_fib_sum_data(self):
        src = '''int fib(int n){return n<2?n:fib(n-1)+fib(n-2);}
int arr[8]={5,3,8,1,9,2,7,4};
int sum(void){int s=0;for(int i=0;i<8;i++)s+=arr[i];return s;}
__attribute__((section(".text.start"))) int _start(void){return fib(10)+sum()-39+(arr[2]&0xf);}
'''
        # fib(10)=55, sum=39, arr[2]&0xf=8 -> 55+39-39+8 = 63
        self.assertEqual(run_c(src), 63)

import subprocess

def host_expected(src):
    with tempfile.TemporaryDirectory() as td:
        c = Path(td, "h.c"); c.write_text("#define _start guest_start\n" + src + "\nint main(void){return guest_start() & 0xff;}\n")
        subprocess.check_call(["gcc", "-O0", "-w", str(c), "-o", str(Path(td, "h"))])
        return subprocess.run([str(Path(td, "h"))]).returncode

PROGS = {
 "strops": '''static char buf[64]; static unsigned h(const char*s){unsigned x=5381;while(*s)x=x*33+(unsigned char)*s++;return x;}
__attribute__((section(".text.start"))) int _start(void){for(int i=0;i<63;i++)buf[i]='a'+(i%26);buf[63]=0;return (int)(h(buf)&0x7f);}''',
 "switch": '''int f(int k){switch(k){case 0:return 3;case 1:return 9;case 2:return 17;case 3:return 5;case 4:return 11;case 5:return 100;case 6:return 7;default:return 1;}}
__attribute__((section(".text.start"))) int _start(void){int s=0;for(int i=0;i<8;i++)s+=f(i);return s&0xff;}''',
 "fnptr": '''typedef int(*F)(int);static int a(int x){return x+1;}static int b(int x){return x*3;}F t[2]={a,b};
__attribute__((section(".text.start"))) int _start(void){return t[0](t[1](13));}''',
 "math": '''__attribute__((section(".text.start"))) int _start(void){volatile unsigned long long x=0x123456789ULL;volatile long long y=-77;volatile unsigned d=13;unsigned long long a=x*7+(x>>3)^(x<<5);long long b=y/5+y%7;unsigned z=(unsigned)a/d;return (int)((a+b+z)&0xff);}''',
 "struct": '''struct S{int a;short b;char c;long long d;};static struct S g[4];
__attribute__((section(".text.start"))) int _start(void){for(int i=0;i<4;i++){g[i].a=i;g[i].b=i*2;g[i].c=i*3;g[i].d=(long long)i<<33;}long long t=0;for(int i=0;i<4;i++)t+=g[i].a+g[i].b+g[i].c+(g[i].d>>33);return (int)t;}''',
 "atomic": '''static int v;__attribute__((section(".text.start"))) int _start(void){__atomic_fetch_add(&v,5,__ATOMIC_SEQ_CST);int e=5;__atomic_compare_exchange_n(&v,&e,9,0,5,5);return __atomic_load_n(&v,__ATOMIC_ACQUIRE);}''',
 "signed": '''static signed char c[4]={-1,2,-3,4};static short s[2]={-300,500};
__attribute__((section(".text.start"))) int _start(void){long long t=0;for(int i=0;i<4;i++)t+=c[i];t+=s[0]+s[1];unsigned u=(unsigned)(-t);return (int)((t*3+u)&0xff);}''',
}

class Differential(unittest.TestCase):
    def test_programs_match_host(self):
        for name, src in PROGS.items():
            for opt in ("-O1", "-O2"):
                with self.subTest(prog=name, opt=opt):
                    self.assertEqual(run_c(src, opt), host_expected(src))


# NEON semantics differential tests: aarch64 branch uses intrinsics/asm,
# host branch is a bit-exact scalar model. Build with CRC enabled and
# general regs allowed so NEON codegen is unconstrained.
NEON_KW = dict(extra_flags=("-mcpu=generic+crc",), general_regs_only=False)

NEON_PROGS = {
"neon_tbl": r'''
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
__attribute__((section(".text.start"))) int _start(void){
    static const uint8_t tab[16]={9,8,7,6,5,4,3,2,1,250,251,252,253,254,255,77};
    static const uint8_t idx[16]={0,15,16,17,255,3,9,10,11,12,13,14,1,2,4,8};
    static const uint8_t accv[16]={101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116};
    uint32_t acc=0;
#if defined(__aarch64__)
    uint8x16_t t=vld1q_u8(tab), ix=vld1q_u8(idx), ac=vld1q_u8(accv);
    uint8x16_t r1=vqtbl1q_u8(t,ix), r2=vqtbx1q_u8(t,ix,ac);
    acc = vmaxvq_u8(r1) + vminvq_u8(r1) + vmaxvq_u8(r2) + vminvq_u8(r2);
#else
    uint8_t mx1=0,mn1=255,mx2=0,mn2=255;
    for(int i=0;i<16;i++){
        uint8_t r1 = idx[i]<16 ? tab[idx[i]] : 0;
        uint8_t r2 = idx[i]<16 ? tab[idx[i]] : accv[i];
        if(r1>mx1)mx1=r1; if(r1<mn1)mn1=r1;
        if(r2>mx2)mx2=r2; if(r2<mn2)mn2=r2;
    }
    acc = mx1+mn1+mx2+mn2;
#endif
    return (int)(acc & 0xFF);
}''',
"neon_shifts": r'''
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
__attribute__((section(".text.start"))) int _start(void){
    static const int32_t A[4]={0x12345678,-1000000,2147483647,-2147483647-1};
    static const uint8_t B[16]={1,2,127,128,255,64,32,16,9,99,200,0,17,34,68,136};
    static const int16_t C[8]={-32768,32767,1000,-1000,12345,-22222,0,-1};
    static const uint64_t D[2]={0x0123456789ABCDEFULL,0xFEDCBA9876543210ULL};
    static const int32_t s32a[4]={-1,0,1,-2147483647-1};
    uint32_t acc=0;
#if defined(__aarch64__)
    int32x4_t a=vld1q_s32(A);
    int32x4_t r1=vshlq_n_s32(a,5), r2=vshrq_n_s32(a,5), r3=vshrq_n_s32(a,31);
    acc += (uint32_t)vaddvq_s32(r1) + (uint32_t)vaddvq_s32(r2) + (uint32_t)vaddvq_s32(r3);
    uint8x16_t b=vld1q_u8(B);
    acc += vmaxvq_u8(vshrq_n_u8(b,8)) + vminvq_u8(vshrq_n_u8(b,8));
    acc += vmaxvq_u8(vshrq_n_u8(b,7)) + vminvq_u8(vshrq_n_u8(b,7));
    acc += vmaxvq_u8(vshlq_n_u8(b,4)) + vminvq_u8(vshlq_n_u8(b,4));
    int16x8_t c=vld1q_s16(C);
    union{int16x8_t v; int16_t s[8];} c16;
    c16.v=vshrq_n_s16(c,16); for(int i=0;i<8;i++) acc += (uint32_t)c16.s[i];
    c16.v=vshlq_n_s16(c,15); for(int i=0;i<8;i++) acc += (uint32_t)c16.s[i];
    uint64x2_t d=vld1q_u64(D);
    union{uint64x2_t v; uint64_t u[2];} c64;
    c64.v=vshlq_n_u64(d,63);
    acc += (uint32_t)(c64.u[0] + c64.u[1]) & 0xFFFFFFFFu;
    int32x4_t sa=vld1q_s32(s32a);
    acc += (uint32_t)vaddvq_s32(vshrq_n_s32(sa,31));
#else
    for(int i=0;i<4;i++){ uint32_t v=(uint32_t)A[i];
        acc += (uint32_t)(int32_t)(v<<5) + (uint32_t)(A[i]>>5) + (uint32_t)(A[i]>>31); }
    uint8_t mx,mn;
    mx=0;mn=255; for(int i=0;i<16;i++){uint8_t r=0; if(r>mx)mx=r; if(r<mn)mn=r;} acc+=mx+mn;
    mx=0;mn=255; for(int i=0;i<16;i++){uint8_t r=B[i]>>7; if(r>mx)mx=r; if(r<mn)mn=r;} acc+=mx+mn;
    mx=0;mn=255; for(int i=0;i<16;i++){uint8_t r=(uint8_t)(B[i]<<4); if(r>mx)mx=r; if(r<mn)mn=r;} acc+=mx+mn;
    for(int i=0;i<8;i++) acc += (uint32_t)(C[i]<0?-1:0);
    for(int i=0;i<8;i++) acc += (uint32_t)(int32_t)(int16_t)((uint16_t)C[i]<<15);
    acc += (uint32_t)(uint64_t)((D[0]<<63)+(D[1]<<63));
    for(int i=0;i<4;i++) acc += (uint32_t)(s32a[i]>>31);
#endif
    return (int)((acc ^ (acc>>13)) & 0xFF);
}''',
"neon_perm": r'''
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
__attribute__((section(".text.start"))) int _start(void){
    static const uint8_t A[16]={1,8,15,22,29,36,43,50,57,64,71,78,85,92,99,106};
    static const uint8_t B[16]={200,197,194,191,188,185,182,179,176,173,170,167,164,161,158,155};
    uint8_t out[16][16]; uint32_t acc=0;
#if defined(__aarch64__)
    uint8x16_t a=vld1q_u8(A), b=vld1q_u8(B);
    uint8x16_t r[10];
    r[0]=vzip1q_u8(a,b); r[1]=vzip2q_u8(a,b);
    r[2]=vuzp1q_u8(a,b); r[3]=vuzp2q_u8(a,b);
    r[4]=vtrn1q_u8(a,b); r[5]=vtrn2q_u8(a,b);
    r[6]=vextq_u8(a,b,5); r[7]=vextq_u8(a,b,15);
    r[8]=vrev64q_u8(a); r[9]=vrev64q_u8(b);
    for(int k=0;k<10;k++) vst1q_u8(out[k], r[k]);
    uint8_t byte=0x5A;
    uint8x16_t lane=vld1q_lane_u8(&byte, vdupq_n_u8(0), 7);
    vst1q_u8(out[10], lane);
    uint8_t ob[16]; for(int i=0;i<16;i++) ob[i]=0xEE;
    vst1q_lane_u8(ob, a, 3);
    for(int i=0;i<16;i++) out[11][i]=ob[i];
    int32x4_t dv=vdupq_n_s32(-777);
    int32_t db[4]; vst1q_s32(db, dv);
    acc += (uint32_t)(db[0]+db[1]+db[2]+db[3]);
    uint8_t one=0x77; uint8x16_t lv;
    asm volatile("ld1r { %0.16b }, [%1]" : "=w"(lv) : "r"(&one) : "memory");
    vst1q_u8(out[12], lv);
#else
    for(int i=0;i<8;i++){ out[0][2*i]=A[i]; out[0][2*i+1]=B[i]; out[1][2*i]=A[8+i]; out[1][2*i+1]=B[8+i]; }
    for(int i=0;i<8;i++){ out[2][i]=A[2*i]; out[2][8+i]=B[2*i]; out[3][i]=A[2*i+1]; out[3][8+i]=B[2*i+1]; }
    /* TRN1: dst[2i]=A[2i], dst[2i+1]=B[2i]; TRN2: odd indices (verified vs hardware) */
    for(int i=0;i<8;i++){ out[4][2*i]=A[2*i]; out[4][2*i+1]=B[2*i]; out[5][2*i]=A[2*i+1]; out[5][2*i+1]=B[2*i+1]; }
    for(int i=0;i<16;i++){ int j=i+5; out[6][i]= j<16?A[j]:B[j-16]; }
    for(int i=0;i<16;i++){ int j=i+15; out[7][i]= j<16?A[j]:B[j-16]; }
    for(int i=0;i<8;i++){ out[8][i]=A[7-i]; out[8][8+i]=A[15-i]; out[9][i]=B[7-i]; out[9][8+i]=B[15-i]; }
    for(int i=0;i<16;i++) out[10][i]=0;
    out[10][7]=0x5A;
    for(int i=0;i<16;i++) out[11][i]=0xEE;
    out[11][0]=A[3];
    for(int i=0;i<16;i++) out[12][i]=0x77;
    acc += (uint32_t)(-777*4);
#endif
    for(int k=0;k<13;k++) for(int i=0;i<16;i++) acc += out[k][i] * (uint32_t)(i+1);
    return (int)((acc ^ (acc>>9)) & 0xFF);
}''',
"neon_fcm": r'''
#include <stdint.h>
#if !defined(__aarch64__)
#include <math.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
static void storef(uint32_t *dst, float32x4_t v){ union{float32x4_t v; uint32_t u[4];} c; c.v=v; dst[0]=c.u[0];dst[1]=c.u[1];dst[2]=c.u[2];dst[3]=c.u[3]; }
static float32x4_t frecps(float32x4_t a, float32x4_t b){ float32x4_t r; asm("frecps %0.4s, %1.4s, %2.4s":"=w"(r):"w"(a),"w"(b)); return r; }
#endif
static float mkf(uint32_t u){ union{uint32_t u; float f;} c; c.u=u; return c.f; }
__attribute__((section(".text.start"))) int _start(void){
    float nanv=mkf(0x7FC00000u), infv=mkf(0x7F800000u);
    static const float A1[4]={0.0f,-0.0f,2.5f,-2.5f};
    static const float B1[4]={0.0f,0.0f,2.5f,2.5f};
    float A2[4]={nanv,infv,-infv,1e30f};
    float B2[4]={1.0f,infv,0.0f,1e30f};
    static const float FA[4]={0.25f,0.5f,0.125f,0.75f};
    static const float FB[4]={4.0f,3.0f,8.0f,2.0f};
    static const float SX[4]={0.5f,1.5f,3.0f,0.25f};
    static const float SY[4]={4.0f,1.0f,0.0625f,16.0f};
    uint32_t r[10][4]; uint32_t acc=0;
#if defined(__aarch64__)
    float32x4_t a1=vld1q_f32(A1), b1=vld1q_f32(B1), a2=vld1q_f32(A2), b2=vld1q_f32(B2);
    storef(r[0], vceqq_f32(a1,b1));
    storef(r[1], vcgeq_f32(a1,b1));
    storef(r[2], vcgtq_f32(a1,b1));
    storef(r[3], vceqq_f32(a2,b2));
    storef(r[4], vcgtq_f32(a2,b2));
    storef(r[5], vcgeq_f32(a2,b2));
    storef(r[6], vceqzq_f32(a1));
    storef(r[7], vcgtzq_f32(a2));
    storef(r[8], frecps(vld1q_f32(FA), vld1q_f32(FB)));
    storef(r[9], vrsqrtsq_f32(vld1q_f32(SX), vld1q_f32(SY)));
#else
    for(int i=0;i<4;i++){
        r[0][i]=(A1[i]==B1[i])?0xFFFFFFFFu:0;
        r[1][i]=(A1[i]>=B1[i])?0xFFFFFFFFu:0;
        r[2][i]=(A1[i]>B1[i])?0xFFFFFFFFu:0;
        r[3][i]=(A2[i]==B2[i])?0xFFFFFFFFu:0;
        r[4][i]=(A2[i]>B2[i])?0xFFFFFFFFu:0;
        r[5][i]=(A2[i]>=B2[i])?0xFFFFFFFFu:0;
        r[6][i]=(A1[i]==0.0f)?0xFFFFFFFFu:0;
        r[7][i]=(A2[i]>0.0f)?0xFFFFFFFFu:0;
        /* FRECPS(a,b)=a*(2-a*b); FRSQRTS(a,b)=a*(3-b*a*a)*0.5 (dyadic values: exact) */
        float fr=FA[i]*(2.0f-FA[i]*FB[i]); uint32_t fu; __builtin_memcpy(&fu,&fr,4); r[8][i]=fu;
        float sr=SX[i]*(3.0f-SY[i]*SX[i]*SX[i])*0.5f; uint32_t su; __builtin_memcpy(&su,&sr,4); r[9][i]=su;
    }
#endif
    for(int k=0;k<10;k++) for(int i=0;i<4;i++) acc += r[k][i] ^ (r[k][i]>>16);
    return (int)((acc ^ (acc>>7)) & 0xFF);
}''',
"neon_crc": r'''
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_acle.h>
#endif
static uint32_t crc_step(uint32_t crc, uint8_t b, uint32_t poly){
    crc ^= b;
    for(int i=0;i<8;i++) crc = (crc>>1) ^ (poly & (uint32_t)-(int32_t)(crc&1));
    return crc;
}
__attribute__((section(".text.start"))) int _start(void){
    uint32_t c=0xFFFFFFFFu, cc=0xFFFFFFFFu;
#if defined(__aarch64__)
    c=__crc32b(c,0x12); c=__crc32h(c,0x3456); c=__crc32w(c,0x789ABCDE); c=__crc32d(c,0x0123456789ABCDEFULL);
    cc=__crc32cb(cc,0x12); cc=__crc32ch(cc,0x3456); cc=__crc32cw(cc,0x789ABCDE); cc=__crc32cd(cc,0x0123456789ABCDEFULL);
#else
    static const uint8_t ib[]={0x12,0x56,0x34,0xDE,0xBC,0x9A,0x78,0xEF,0xCD,0xAB,0x89,0x67,0x45,0x23,0x01};
    for(unsigned i=0;i<sizeof(ib);i++){ c=crc_step(c,ib[i],0xEDB88320u); cc=crc_step(cc,ib[i],0x82F63B78u); }
#endif
    uint32_t acc = c ^ cc;
    return (int)(((acc>>16) ^ acc) & 0xFF);
}''',
"fp_scalar": r'''
#include <stdint.h>
#if !defined(__aarch64__)
#include <math.h>
#endif
static uint32_t fbits(float f){ union{float f; uint32_t u;} c; c.f=f; return c.u; }
#if defined(__aarch64__)
/* %w modifier: force s-register names (zig IAS rejects v-names for scalar FP) */
static float fmax_(float a,float b){ float r; asm("fmax %w0, %w1, %w2":"=w"(r):"w"(a),"w"(b)); return r; }
static float fmin_(float a,float b){ float r; asm("fmin %w0, %w1, %w2":"=w"(r):"w"(a),"w"(b)); return r; }
static float fmadd_(float a,float b,float c){ float r; asm("fmadd %w0, %w1, %w2, %w3":"=w"(r):"w"(a),"w"(b),"w"(c)); return r; }
static float fnmsub_(float a,float b,float c){ float r; asm("fnmsub %w0, %w1, %w2, %w3":"=w"(r):"w"(a),"w"(b),"w"(c)); return r; }
static float fcsel_eq(float a,float b,float x,float y){ float r; asm("fcmp %w1, %w2\n\tfcsel %w0, %w3, %w4, eq":"=w"(r):"w"(a),"w"(b),"w"(x),"w"(y)); return r; }
static float fcsel_lt(float a,float b,float x,float y){ float r; asm("fcmp %w1, %w2\n\tfcsel %w0, %w3, %w4, lt":"=w"(r):"w"(a),"w"(b),"w"(x),"w"(y)); return r; }
static float fcsel_gt(float a,float b,float x,float y){ float r; asm("fcmp %w1, %w2\n\tfcsel %w0, %w3, %w4, gt":"=w"(r):"w"(a),"w"(b),"w"(x),"w"(y)); return r; }
static float fcsel_ge(float a,float b,float x,float y){ float r; asm("fcmp %w1, %w2\n\tfcsel %w0, %w3, %w4, ge":"=w"(r):"w"(a),"w"(b),"w"(x),"w"(y)); return r; }
static float fcsel_le(float a,float b,float x,float y){ float r; asm("fcmp %w1, %w2\n\tfcsel %w0, %w3, %w4, le":"=w"(r):"w"(a),"w"(b),"w"(x),"w"(y)); return r; }
static float fcsel_ne(float a,float b,float x,float y){ float r; asm("fcmp %w1, %w2\n\tfcsel %w0, %w3, %w4, ne":"=w"(r):"w"(a),"w"(b),"w"(x),"w"(y)); return r; }
/* asm FCVTZY/ZU: plain casts get constant-folded by clang (overflow -> 0/poison),
   which would bypass the very instructions under test */
static int64_t to_i64(float f){ int64_t r; asm("fcvtzs %0, %w1":"=r"(r):"w"(f)); return r; }
static uint64_t to_u64(float f){ uint64_t r; asm("fcvtzu %0, %w1":"=r"(r):"w"(f)); return r; }
#else
static float fmax_(float a,float b){ return isnan(a)?b:(isnan(b)?a:(a>b?a:b)); }
static float fmin_(float a,float b){ return isnan(a)?b:(isnan(b)?a:(a<b?a:b)); }
static float fmadd_(float a,float b,float c){ return fmaf(a,b,c); }
static float fnmsub_(float a,float b,float c){ return fmaf(-a,b,c); }
static float fcsel_eq(float a,float b,float x,float y){ return (!isnan(a)&&!isnan(b)&&a==b)?x:y; }
/* ARM FCMP unordered sets NZCV=0011, so LT (N!=V) and LE are TRUE on NaN,
   while GT/GE/EQ are false and NE is true. Model that exactly. */
static float fcsel_lt(float a,float b,float x,float y){ return (isnan(a)||isnan(b)||a<b)?x:y; }
static float fcsel_le(float a,float b,float x,float y){ return (isnan(a)||isnan(b)||a<=b)?x:y; }
static float fcsel_ne(float a,float b,float x,float y){ return (a!=b)?x:y; }
static float fcsel_gt(float a,float b,float x,float y){ return (!isnan(a)&&!isnan(b)&&a>b)?x:y; }
static float fcsel_ge(float a,float b,float x,float y){ return (!isnan(a)&&!isnan(b)&&a>=b)?x:y; }
static int64_t to_i64(float f){
    if(isnan(f)) return 0;
    if(f>=9223372036854775808.0f) return INT64_MAX;
    if(f<-9223372036854775808.0f) return INT64_MIN;
    return (int64_t)f;
}
static uint64_t to_u64(float f){
    if(isnan(f)) return 0;
    if(f<0.0f) return 0;
    if(f>=18446744073709551616.0f) return UINT64_MAX;
    return (uint64_t)f;
}
#endif
__attribute__((section(".text.start"))) int _start(void){
    union{uint32_t u; float f;} cv; cv.u=0x7FC00000u; float nanv=cv.f;
    uint32_t acc=0;
    acc += fbits(fmax_(2.5f,nanv)) + fbits(fmax_(nanv,2.5f));
    acc += fbits(fmin_(nanv,-3.25f)) + fbits(fmin_(-3.25f,nanv));
    acc += fbits(fmax_(-0.0f,0.0f)) + fbits(fmax_(0.0f,-0.0f));
    acc += fbits(fmin_(-0.0f,0.0f)) + fbits(fmin_(0.0f,-0.0f));
    acc += fbits(fmadd_(1.1f,2.2f,3.3f)) + fbits(fmadd_(-0.7f,13.13f,0.5f));
    acc += fbits(fnmsub_(1.1f,2.2f,3.3f)) + fbits(fnmsub_(2.0f,3.0f,10.0f));
    acc += fbits(fcsel_eq(1.0f,1.0f,10.0f,20.0f)) + fbits(fcsel_eq(1.0f,2.0f,10.0f,20.0f));
    acc += fbits(fcsel_lt(nanv,1.0f,10.0f,20.0f)) + fbits(fcsel_lt(1.0f,2.0f,10.0f,20.0f));
    acc += fbits(fcsel_gt(-0.0f,0.0f,10.0f,20.0f)) + fbits(fcsel_gt(3.0f,2.0f,10.0f,20.0f));
    acc += fbits(fcsel_ge(2.0f,2.0f,10.0f,20.0f)) + fbits(fcsel_ge(nanv,nanv,10.0f,20.0f));
    acc += fbits(fcsel_le(nanv,1.0f,10.0f,20.0f)) + fbits(fcsel_le(2.0f,2.0f,10.0f,20.0f));
    acc += fbits(fcsel_ne(nanv,1.0f,10.0f,20.0f)) + fbits(fcsel_ne(5.0f,5.0f,10.0f,20.0f));
    acc += (uint32_t)to_i64(1e30f) + (uint32_t)to_i64(-1e30f) + (uint32_t)to_i64(nanv);
    acc += (uint32_t)to_i64(123.75f) + (uint32_t)to_i64(-123.75f);
    acc += (uint32_t)(to_i64(-1e30f)>>32);
    acc += (uint32_t)to_u64(-1.0f) + (uint32_t)to_u64(1e30f) + (uint32_t)to_u64(nanv);
    acc += (uint32_t)(to_u64(1e30f)>>40) + (uint32_t)to_u64(123.75f);
    return (int)((acc ^ (acc>>11)) & 0xFF);
}''',
}


class NeonDifferential(unittest.TestCase):
    def test_neon_programs_match_host(self):
        for name, src in NEON_PROGS.items():
            for opt in ("-O1", "-O2"):
                with self.subTest(prog=name, opt=opt):
                    self.assertEqual(run_c(src, opt, **NEON_KW), host_expected(src))


if __name__ == "__main__":
    unittest.main()
