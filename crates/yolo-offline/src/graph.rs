// 由 tools/export_graph.py 从附件中的 TFLite 图生成。tN 对应原图第 N 号张量。
// 参数以 (字节偏移, f32 元素数) 定位。索引和形状常量已折叠。
use super::kernels::*;

#[rustfmt::skip]
pub(super) fn forward(blob: &[u8], images: &[f32]) -> Vec<f32> {
    // 000 PAD  [1, 322, 322, 3]
    let t204 = pad(images, [320, 320, 3]);
    // 001 CONV_2D  [1, 160, 160, 32]
    let t175 = coefficients(blob, 30816, 864);
    let t85 = coefficients(blob, 35470980, 32);
    let t205 = conv(&t204, &t175, &t85, [322, 322, 3], 3, 2);
    drop(t204);
    drop(t175);
    drop(t85);
    // 002 LOGISTIC  [1, 160, 160, 32]
    let t206 = logistic(&t205);
    // 003 MUL  [1, 160, 160, 32]
    let t207 = pair(&t205, &t206, |x, y| x * y);
    drop(t205);
    drop(t206);
    // 004 PAD  [1, 162, 162, 32]
    let t208 = pad(&t207, [160, 160, 32]);
    drop(t207);
    // 005 CONV_2D  [1, 80, 80, 64]
    let t174 = coefficients(blob, 34284, 18432);
    let t84 = coefficients(blob, 35471120, 64);
    let t209 = conv(&t208, &t174, &t84, [162, 162, 32], 3, 2);
    drop(t208);
    drop(t174);
    drop(t84);
    // 006 LOGISTIC  [1, 80, 80, 64]
    let t210 = logistic(&t209);
    // 007 MUL  [1, 80, 80, 64]
    let t211 = pair(&t209, &t210, |x, y| x * y);
    drop(t209);
    drop(t210);
    // 008 CONV_2D  [1, 80, 80, 64]
    let t173 = coefficients(blob, 108024, 4096);
    let t83 = coefficients(blob, 35471388, 64);
    let t212 = conv(&t211, &t173, &t83, [80, 80, 64], 1, 1);
    drop(t211);
    drop(t173);
    drop(t83);
    // 009 LOGISTIC  [1, 80, 80, 64]
    let t213 = logistic(&t212);
    // 010 MUL  [1, 80, 80, 64]
    let t214 = pair(&t212, &t213, |x, y| x * y);
    drop(t212);
    drop(t213);
    // 011 SPLIT_V  [1, 80, 80, 32], [1, 80, 80, 32]
    let [t215, t216] = split(&t214, [32, 32]);
    drop(t214);
    // 012 CONV_2D  [1, 80, 80, 16]
    let t172 = coefficients(blob, 124420, 4608);
    let t82 = coefficients(blob, 35471656, 16);
    let t217 = conv(&t216, &t172, &t82, [80, 80, 32], 3, 1);
    drop(t172);
    drop(t82);
    // 013 LOGISTIC  [1, 80, 80, 16]
    let t218 = logistic(&t217);
    // 014 MUL  [1, 80, 80, 16]
    let t219 = pair(&t217, &t218, |x, y| x * y);
    drop(t217);
    drop(t218);
    // 015 CONV_2D  [1, 80, 80, 32]
    let t171 = coefficients(blob, 142864, 4608);
    let t81 = coefficients(blob, 35471732, 32);
    let t220 = conv(&t219, &t171, &t81, [80, 80, 16], 3, 1);
    drop(t219);
    drop(t171);
    drop(t81);
    // 016 LOGISTIC  [1, 80, 80, 32]
    let t221 = logistic(&t220);
    // 017 MUL  [1, 80, 80, 32]
    let t222 = pair(&t220, &t221, |x, y| x * y);
    drop(t220);
    drop(t221);
    // 018 ADD  [1, 80, 80, 32]
    let t223 = pair(&t216, &t222, |x, y| x + y);
    drop(t222);
    // 019 CONCATENATION  [1, 80, 80, 96]
    let t224 = concat(&[&t215, &t216, &t223], 6400);
    drop(t215);
    drop(t216);
    drop(t223);
    // 020 CONV_2D  [1, 80, 80, 128]
    let t169 = coefficients(blob, 161832, 12288);
    let t80 = coefficients(blob, 35471872, 128);
    let t225 = conv(&t224, &t169, &t80, [80, 80, 96], 1, 1);
    drop(t224);
    drop(t169);
    drop(t80);
    // 021 LOGISTIC  [1, 80, 80, 128]
    let t226 = logistic(&t225);
    // 022 MUL  [1, 80, 80, 128]
    let t227 = pair(&t225, &t226, |x, y| x * y);
    drop(t225);
    drop(t226);
    // 023 PAD  [1, 82, 82, 128]
    let t228 = pad(&t227, [80, 80, 128]);
    drop(t227);
    // 024 CONV_2D  [1, 40, 40, 128]
    let t168 = coefficients(blob, 210996, 147456);
    let t79 = coefficients(blob, 35472396, 128);
    let t229 = conv(&t228, &t168, &t79, [82, 82, 128], 3, 2);
    drop(t228);
    drop(t168);
    drop(t79);
    // 025 LOGISTIC  [1, 40, 40, 128]
    let t230 = logistic(&t229);
    // 026 MUL  [1, 40, 40, 128]
    let t231 = pair(&t229, &t230, |x, y| x * y);
    drop(t229);
    drop(t230);
    // 027 CONV_2D  [1, 40, 40, 128]
    let t167 = coefficients(blob, 800832, 16384);
    let t78 = coefficients(blob, 35472920, 128);
    let t232 = conv(&t231, &t167, &t78, [40, 40, 128], 1, 1);
    drop(t231);
    drop(t167);
    drop(t78);
    // 028 LOGISTIC  [1, 40, 40, 128]
    let t233 = logistic(&t232);
    // 029 MUL  [1, 40, 40, 128]
    let t234 = pair(&t232, &t233, |x, y| x * y);
    drop(t232);
    drop(t233);
    // 030 SPLIT_V  [1, 40, 40, 64], [1, 40, 40, 64]
    let [t235, t236] = split(&t234, [64, 64]);
    drop(t234);
    // 031 CONV_2D  [1, 40, 40, 32]
    let t166 = coefficients(blob, 866380, 18432);
    let t77 = coefficients(blob, 35473444, 32);
    let t237 = conv(&t236, &t166, &t77, [40, 40, 64], 3, 1);
    drop(t166);
    drop(t77);
    // 032 LOGISTIC  [1, 40, 40, 32]
    let t238 = logistic(&t237);
    // 033 MUL  [1, 40, 40, 32]
    let t239 = pair(&t237, &t238, |x, y| x * y);
    drop(t237);
    drop(t238);
    // 034 CONV_2D  [1, 40, 40, 64]
    let t165 = coefficients(blob, 940120, 18432);
    let t76 = coefficients(blob, 35473584, 64);
    let t240 = conv(&t239, &t165, &t76, [40, 40, 32], 3, 1);
    drop(t239);
    drop(t165);
    drop(t76);
    // 035 LOGISTIC  [1, 40, 40, 64]
    let t241 = logistic(&t240);
    // 036 MUL  [1, 40, 40, 64]
    let t242 = pair(&t240, &t241, |x, y| x * y);
    drop(t240);
    drop(t241);
    // 037 ADD  [1, 40, 40, 64]
    let t243 = pair(&t236, &t242, |x, y| x + y);
    drop(t242);
    // 038 CONCATENATION  [1, 40, 40, 192]
    let t244 = concat(&[&t235, &t236, &t243], 1600);
    drop(t235);
    drop(t236);
    drop(t243);
    // 039 CONV_2D  [1, 40, 40, 256]
    let t164 = coefficients(blob, 1013860, 49152);
    let t75 = coefficients(blob, 35473852, 256);
    let t245 = conv(&t244, &t164, &t75, [40, 40, 192], 1, 1);
    drop(t244);
    drop(t164);
    drop(t75);
    // 040 LOGISTIC  [1, 40, 40, 256]
    let t246 = logistic(&t245);
    // 041 MUL  [1, 40, 40, 256]
    let t247 = pair(&t245, &t246, |x, y| x * y);
    drop(t245);
    drop(t246);
    // 042 PAD  [1, 42, 42, 256]
    let t248 = pad(&t247, [40, 40, 256]);
    // 043 CONV_2D  [1, 20, 20, 256]
    let t163 = coefficients(blob, 1210480, 589824);
    let t74 = coefficients(blob, 35474888, 256);
    let t249 = conv(&t248, &t163, &t74, [42, 42, 256], 3, 2);
    drop(t248);
    drop(t163);
    drop(t74);
    // 044 LOGISTIC  [1, 20, 20, 256]
    let t250 = logistic(&t249);
    // 045 MUL  [1, 20, 20, 256]
    let t251 = pair(&t249, &t250, |x, y| x * y);
    drop(t249);
    drop(t250);
    // 046 CONV_2D  [1, 20, 20, 256]
    let t162 = coefficients(blob, 3569788, 65536);
    let t73 = coefficients(blob, 35475924, 256);
    let t252 = conv(&t251, &t162, &t73, [20, 20, 256], 1, 1);
    drop(t251);
    drop(t162);
    drop(t73);
    // 047 LOGISTIC  [1, 20, 20, 256]
    let t253 = logistic(&t252);
    // 048 MUL  [1, 20, 20, 256]
    let t254 = pair(&t252, &t253, |x, y| x * y);
    drop(t252);
    drop(t253);
    // 049 SPLIT_V  [1, 20, 20, 128], [1, 20, 20, 128]
    let [t255, t256] = split(&t254, [128, 128]);
    drop(t254);
    // 050 CONV_2D  [1, 20, 20, 64]
    let t161 = coefficients(blob, 3831944, 8192);
    let t72 = coefficients(blob, 35476960, 64);
    let t257 = conv(&t256, &t161, &t72, [20, 20, 128], 1, 1);
    drop(t161);
    drop(t72);
    // 051 LOGISTIC  [1, 20, 20, 64]
    let t258 = logistic(&t257);
    // 052 MUL  [1, 20, 20, 64]
    let t259 = pair(&t257, &t258, |x, y| x * y);
    drop(t257);
    drop(t258);
    // 053 CONV_2D  [1, 20, 20, 64]
    let t160 = coefficients(blob, 3864724, 36864);
    let t71 = coefficients(blob, 35477228, 64);
    let t260 = conv(&t259, &t160, &t71, [20, 20, 64], 3, 1);
    drop(t160);
    drop(t71);
    // 054 LOGISTIC  [1, 20, 20, 64]
    let t261 = logistic(&t260);
    // 055 MUL  [1, 20, 20, 64]
    let t262 = pair(&t260, &t261, |x, y| x * y);
    drop(t260);
    drop(t261);
    // 056 CONV_2D  [1, 20, 20, 64]
    let t159 = coefficients(blob, 4012192, 36864);
    let t70 = coefficients(blob, 35477496, 64);
    let t263 = conv(&t262, &t159, &t70, [20, 20, 64], 3, 1);
    drop(t262);
    drop(t159);
    drop(t70);
    // 057 LOGISTIC  [1, 20, 20, 64]
    let t264 = logistic(&t263);
    // 058 MUL  [1, 20, 20, 64]
    let t265 = pair(&t263, &t264, |x, y| x * y);
    drop(t263);
    drop(t264);
    // 059 ADD  [1, 20, 20, 64]
    let t266 = pair(&t259, &t265, |x, y| x + y);
    drop(t259);
    drop(t265);
    // 060 CONV_2D  [1, 20, 20, 64]
    let t158 = coefficients(blob, 4159660, 36864);
    let t69 = coefficients(blob, 35477764, 64);
    let t267 = conv(&t266, &t158, &t69, [20, 20, 64], 3, 1);
    drop(t158);
    drop(t69);
    // 061 LOGISTIC  [1, 20, 20, 64]
    let t268 = logistic(&t267);
    // 062 MUL  [1, 20, 20, 64]
    let t269 = pair(&t267, &t268, |x, y| x * y);
    drop(t267);
    drop(t268);
    // 063 CONV_2D  [1, 20, 20, 64]
    let t157 = coefficients(blob, 4307128, 36864);
    let t68 = coefficients(blob, 35478032, 64);
    let t270 = conv(&t269, &t157, &t68, [20, 20, 64], 3, 1);
    drop(t269);
    drop(t157);
    drop(t68);
    // 064 LOGISTIC  [1, 20, 20, 64]
    let t271 = logistic(&t270);
    // 065 MUL  [1, 20, 20, 64]
    let t272 = pair(&t270, &t271, |x, y| x * y);
    drop(t270);
    drop(t271);
    // 066 ADD  [1, 20, 20, 64]
    let t273 = pair(&t266, &t272, |x, y| x + y);
    drop(t266);
    drop(t272);
    // 067 CONV_2D  [1, 20, 20, 64]
    let t156 = coefficients(blob, 4454596, 8192);
    let t67 = coefficients(blob, 35478300, 64);
    let t274 = conv(&t256, &t156, &t67, [20, 20, 128], 1, 1);
    drop(t156);
    drop(t67);
    // 068 LOGISTIC  [1, 20, 20, 64]
    let t275 = logistic(&t274);
    // 069 MUL  [1, 20, 20, 64]
    let t276 = pair(&t274, &t275, |x, y| x * y);
    drop(t274);
    drop(t275);
    // 070 CONCATENATION  [1, 20, 20, 128]
    let t277 = concat(&[&t273, &t276], 400);
    drop(t273);
    drop(t276);
    // 071 CONV_2D  [1, 20, 20, 128]
    let t155 = coefficients(blob, 4487376, 16384);
    let t66 = coefficients(blob, 35478568, 128);
    let t278 = conv(&t277, &t155, &t66, [20, 20, 128], 1, 1);
    drop(t277);
    drop(t155);
    drop(t66);
    // 072 LOGISTIC  [1, 20, 20, 128]
    let t279 = logistic(&t278);
    // 073 MUL  [1, 20, 20, 128]
    let t280 = pair(&t278, &t279, |x, y| x * y);
    drop(t278);
    drop(t279);
    // 074 CONCATENATION  [1, 20, 20, 384]
    let t281 = concat(&[&t255, &t256, &t280], 400);
    drop(t255);
    drop(t256);
    drop(t280);
    // 075 CONV_2D  [1, 20, 20, 256]
    let t154 = coefficients(blob, 4552924, 98304);
    let t65 = coefficients(blob, 35479092, 256);
    let t282 = conv(&t281, &t154, &t65, [20, 20, 384], 1, 1);
    drop(t281);
    drop(t154);
    drop(t65);
    // 076 LOGISTIC  [1, 20, 20, 256]
    let t283 = logistic(&t282);
    // 077 MUL  [1, 20, 20, 256]
    let t284 = pair(&t282, &t283, |x, y| x * y);
    drop(t282);
    drop(t283);
    // 078 PAD  [1, 22, 22, 256]
    let t285 = pad(&t284, [20, 20, 256]);
    // 079 CONV_2D  [1, 10, 10, 512]
    let t153 = coefficients(blob, 4946152, 1179648);
    let t64 = coefficients(blob, 35480128, 512);
    let t286 = conv(&t285, &t153, &t64, [22, 22, 256], 3, 2);
    drop(t285);
    drop(t153);
    drop(t64);
    // 080 LOGISTIC  [1, 10, 10, 512]
    let t287 = logistic(&t286);
    // 081 MUL  [1, 10, 10, 512]
    let t288 = pair(&t286, &t287, |x, y| x * y);
    drop(t286);
    drop(t287);
    // 082 CONV_2D  [1, 10, 10, 512]
    let t152 = coefficients(blob, 9664756, 262144);
    let t63 = coefficients(blob, 35482188, 512);
    let t289 = conv(&t288, &t152, &t63, [10, 10, 512], 1, 1);
    drop(t288);
    drop(t152);
    drop(t63);
    // 083 LOGISTIC  [1, 10, 10, 512]
    let t290 = logistic(&t289);
    // 084 MUL  [1, 10, 10, 512]
    let t291 = pair(&t289, &t290, |x, y| x * y);
    drop(t289);
    drop(t290);
    // 085 SPLIT_V  [1, 10, 10, 256], [1, 10, 10, 256]
    let [t292, t293] = split(&t291, [256, 256]);
    drop(t291);
    // 086 CONV_2D  [1, 10, 10, 128]
    let t151 = coefficients(blob, 10713344, 32768);
    let t62 = coefficients(blob, 35484248, 128);
    let t294 = conv(&t293, &t151, &t62, [10, 10, 256], 1, 1);
    drop(t151);
    drop(t62);
    // 087 LOGISTIC  [1, 10, 10, 128]
    let t295 = logistic(&t294);
    // 088 MUL  [1, 10, 10, 128]
    let t296 = pair(&t294, &t295, |x, y| x * y);
    drop(t294);
    drop(t295);
    // 089 CONV_2D  [1, 10, 10, 128]
    let t150 = coefficients(blob, 10844428, 147456);
    let t61 = coefficients(blob, 35484772, 128);
    let t297 = conv(&t296, &t150, &t61, [10, 10, 128], 3, 1);
    drop(t150);
    drop(t61);
    // 090 LOGISTIC  [1, 10, 10, 128]
    let t298 = logistic(&t297);
    // 091 MUL  [1, 10, 10, 128]
    let t299 = pair(&t297, &t298, |x, y| x * y);
    drop(t297);
    drop(t298);
    // 092 CONV_2D  [1, 10, 10, 128]
    let t149 = coefficients(blob, 11434264, 147456);
    let t60 = coefficients(blob, 35485296, 128);
    let t300 = conv(&t299, &t149, &t60, [10, 10, 128], 3, 1);
    drop(t299);
    drop(t149);
    drop(t60);
    // 093 LOGISTIC  [1, 10, 10, 128]
    let t301 = logistic(&t300);
    // 094 MUL  [1, 10, 10, 128]
    let t302 = pair(&t300, &t301, |x, y| x * y);
    drop(t300);
    drop(t301);
    // 095 ADD  [1, 10, 10, 128]
    let t303 = pair(&t296, &t302, |x, y| x + y);
    drop(t296);
    drop(t302);
    // 096 CONV_2D  [1, 10, 10, 128]
    let t148 = coefficients(blob, 12024100, 147456);
    let t59 = coefficients(blob, 35485820, 128);
    let t304 = conv(&t303, &t148, &t59, [10, 10, 128], 3, 1);
    drop(t148);
    drop(t59);
    // 097 LOGISTIC  [1, 10, 10, 128]
    let t305 = logistic(&t304);
    // 098 MUL  [1, 10, 10, 128]
    let t306 = pair(&t304, &t305, |x, y| x * y);
    drop(t304);
    drop(t305);
    // 099 CONV_2D  [1, 10, 10, 128]
    let t147 = coefficients(blob, 12613936, 147456);
    let t58 = coefficients(blob, 35486344, 128);
    let t307 = conv(&t306, &t147, &t58, [10, 10, 128], 3, 1);
    drop(t306);
    drop(t147);
    drop(t58);
    // 100 LOGISTIC  [1, 10, 10, 128]
    let t308 = logistic(&t307);
    // 101 MUL  [1, 10, 10, 128]
    let t309 = pair(&t307, &t308, |x, y| x * y);
    drop(t307);
    drop(t308);
    // 102 ADD  [1, 10, 10, 128]
    let t310 = pair(&t303, &t309, |x, y| x + y);
    drop(t303);
    drop(t309);
    // 103 CONV_2D  [1, 10, 10, 128]
    let t146 = coefficients(blob, 13203772, 32768);
    let t57 = coefficients(blob, 35486868, 128);
    let t311 = conv(&t293, &t146, &t57, [10, 10, 256], 1, 1);
    drop(t146);
    drop(t57);
    // 104 LOGISTIC  [1, 10, 10, 128]
    let t312 = logistic(&t311);
    // 105 MUL  [1, 10, 10, 128]
    let t313 = pair(&t311, &t312, |x, y| x * y);
    drop(t311);
    drop(t312);
    // 106 CONCATENATION  [1, 10, 10, 256]
    let t314 = concat(&[&t310, &t313], 100);
    drop(t310);
    drop(t313);
    // 107 CONV_2D  [1, 10, 10, 256]
    let t145 = coefficients(blob, 13334856, 65536);
    let t56 = coefficients(blob, 35487392, 256);
    let t315 = conv(&t314, &t145, &t56, [10, 10, 256], 1, 1);
    drop(t314);
    drop(t145);
    drop(t56);
    // 108 LOGISTIC  [1, 10, 10, 256]
    let t316 = logistic(&t315);
    // 109 MUL  [1, 10, 10, 256]
    let t317 = pair(&t315, &t316, |x, y| x * y);
    drop(t315);
    drop(t316);
    // 110 CONCATENATION  [1, 10, 10, 768]
    let t318 = concat(&[&t292, &t293, &t317], 100);
    drop(t292);
    drop(t293);
    drop(t317);
    // 111 CONV_2D  [1, 10, 10, 512]
    let t144 = coefficients(blob, 13597012, 393216);
    let t55 = coefficients(blob, 35488428, 512);
    let t319 = conv(&t318, &t144, &t55, [10, 10, 768], 1, 1);
    drop(t318);
    drop(t144);
    drop(t55);
    // 112 LOGISTIC  [1, 10, 10, 512]
    let t320 = logistic(&t319);
    // 113 MUL  [1, 10, 10, 512]
    let t321 = pair(&t319, &t320, |x, y| x * y);
    drop(t319);
    drop(t320);
    // 114 CONV_2D  [1, 10, 10, 256]
    let t143 = coefficients(blob, 15169888, 131072);
    let t54 = coefficients(blob, 35490488, 256);
    let t322 = conv(&t321, &t143, &t54, [10, 10, 512], 1, 1);
    drop(t321);
    drop(t143);
    drop(t54);
    // 115 LOGISTIC  [1, 10, 10, 256]
    let t323 = logistic(&t322);
    // 116 MUL  [1, 10, 10, 256]
    let t324 = pair(&t322, &t323, |x, y| x * y);
    drop(t322);
    drop(t323);
    // 117 MAX_POOL_2D  [1, 10, 10, 256]
    let t325 = pool5(&t324, [10, 10, 256]);
    // 118 MAX_POOL_2D  [1, 10, 10, 256]
    let t326 = pool5(&t325, [10, 10, 256]);
    // 119 MAX_POOL_2D  [1, 10, 10, 256]
    let t327 = pool5(&t326, [10, 10, 256]);
    // 120 CONCATENATION  [1, 10, 10, 1024]
    let t328 = concat(&[&t324, &t325, &t326, &t327], 100);
    drop(t324);
    drop(t325);
    drop(t326);
    drop(t327);
    // 121 CONV_2D  [1, 10, 10, 512]
    let t142 = coefficients(blob, 15694188, 524288);
    let t53 = coefficients(blob, 35491524, 512);
    let t329 = conv(&t328, &t142, &t53, [10, 10, 1024], 1, 1);
    drop(t328);
    drop(t142);
    drop(t53);
    // 122 LOGISTIC  [1, 10, 10, 512]
    let t330 = logistic(&t329);
    // 123 MUL  [1, 10, 10, 512]
    let t331 = pair(&t329, &t330, |x, y| x * y);
    drop(t329);
    drop(t330);
    // 124 CONV_2D  [1, 10, 10, 512]
    let t141 = coefficients(blob, 17791352, 262144);
    let t52 = coefficients(blob, 35493584, 512);
    let t332 = conv(&t331, &t141, &t52, [10, 10, 512], 1, 1);
    drop(t331);
    drop(t141);
    drop(t52);
    // 125 LOGISTIC  [1, 10, 10, 512]
    let t333 = logistic(&t332);
    // 126 MUL  [1, 10, 10, 512]
    let t334 = pair(&t332, &t333, |x, y| x * y);
    drop(t332);
    drop(t333);
    // 127 SPLIT_V  [1, 10, 10, 256], [1, 10, 10, 256]
    let [t335, t336] = split(&t334, [256, 256]);
    drop(t334);
    // 128 CONV_2D  [1, 10, 10, 512]
    let t140 = coefficients(blob, 18839940, 131072);
    let t51 = coefficients(blob, 35495644, 512);
    let t337 = conv(&t336, &t140, &t51, [10, 10, 256], 1, 1);
    drop(t140);
    drop(t51);
    // 129 TRANSPOSE  [1, 512, 10, 10]
    let t338 = transpose(&t337, [1, 10, 10, 512], [0, 3, 1, 2]);
    drop(t337);
    // 130 RESHAPE  [1, 4, 128, 100]
    let t339 = t338;
    // 131 SPLIT_V  [1, 4, 32, 100], [1, 4, 32, 100], [1, 4, 64, 100]
    let [t340, t341, t342] = split(&t339, [3200, 3200, 6400]);
    drop(t339);
    // 132 BATCH_MATMUL  [1, 4, 100, 100]
    let t343 = batch_matmul(&t340, &t341, [4, 32, 100], true);
    drop(t340);
    drop(t341);
    // 133 MUL  [1, 4, 100, 100]
    let t189 = coefficients(blob, 12708, 1);
    let t344 = pair(&t343, &t189, |x, y| x * y);
    drop(t343);
    drop(t189);
    // 134 SOFTMAX  [1, 4, 100, 100]
    let t345 = softmax(&t344, 100);
    drop(t344);
    // 135 BATCH_MATMUL  [1, 4, 64, 100]
    let t346 = batch_matmul(&t342, &t345, [4, 64, 100], false);
    drop(t345);
    // 136 RESHAPE  [1, 256, 10, 10]
    let t347 = t346;
    // 137 TRANSPOSE  [1, 10, 10, 256]
    let t348 = transpose(&t347, [1, 256, 10, 10], [0, 2, 3, 1]);
    drop(t347);
    // 138 RESHAPE  [1, 256, 10, 10]
    let t349 = t342;
    // 139 TRANSPOSE  [1, 10, 10, 256]
    let t350 = transpose(&t349, [1, 256, 10, 10], [0, 2, 3, 1]);
    drop(t349);
    // 140 CONV_2D  [1, 10, 10, 256]
    let t139 = coefficients(blob, 19364240, 2304);
    let t50 = coefficients(blob, 35497704, 256);
    let t351 = depthwise(&t350, &transpose(&t139, [256, 3, 3, 1], [3, 1, 2, 0]), &t50, [10, 10, 256]);
    drop(t350);
    drop(t139);
    drop(t50);
    // 141 ADD  [1, 10, 10, 256]
    let t352 = pair(&t348, &t351, |x, y| x + y);
    drop(t348);
    drop(t351);
    // 142 CONV_2D  [1, 10, 10, 256]
    let t138 = coefficients(blob, 19373468, 65536);
    let t49 = coefficients(blob, 35498740, 256);
    let t353 = conv(&t352, &t138, &t49, [10, 10, 256], 1, 1);
    drop(t352);
    drop(t138);
    drop(t49);
    // 143 ADD  [1, 10, 10, 256]
    let t354 = pair(&t336, &t353, |x, y| x + y);
    drop(t336);
    drop(t353);
    // 144 CONV_2D  [1, 10, 10, 512]
    let t137 = coefficients(blob, 19635624, 131072);
    let t48 = coefficients(blob, 35499776, 512);
    let t355 = conv(&t354, &t137, &t48, [10, 10, 256], 1, 1);
    drop(t137);
    drop(t48);
    // 145 LOGISTIC  [1, 10, 10, 512]
    let t356 = logistic(&t355);
    // 146 MUL  [1, 10, 10, 512]
    let t357 = pair(&t355, &t356, |x, y| x * y);
    drop(t355);
    drop(t356);
    // 147 CONV_2D  [1, 10, 10, 256]
    let t136 = coefficients(blob, 20159924, 131072);
    let t47 = coefficients(blob, 35501836, 256);
    let t358 = conv(&t357, &t136, &t47, [10, 10, 512], 1, 1);
    drop(t357);
    drop(t136);
    drop(t47);
    // 148 ADD  [1, 10, 10, 256]
    let t359 = pair(&t354, &t358, |x, y| x + y);
    drop(t354);
    drop(t358);
    // 149 CONCATENATION  [1, 10, 10, 512]
    let t360 = concat(&[&t335, &t359], 100);
    drop(t335);
    drop(t359);
    // 150 CONV_2D  [1, 10, 10, 512]
    let t135 = coefficients(blob, 20684224, 262144);
    let t46 = coefficients(blob, 35502872, 512);
    let t361 = conv(&t360, &t135, &t46, [10, 10, 512], 1, 1);
    drop(t360);
    drop(t135);
    drop(t46);
    // 151 LOGISTIC  [1, 10, 10, 512]
    let t362 = logistic(&t361);
    // 152 MUL  [1, 10, 10, 512]
    let t363 = pair(&t361, &t362, |x, y| x * y);
    drop(t361);
    drop(t362);
    // 153 RESIZE_NEAREST_NEIGHBOR  [1, 20, 20, 512]
    let t364 = upsample2(&t363, [10, 10, 512]);
    // 154 CONCATENATION  [1, 20, 20, 768]
    let t365 = concat(&[&t364, &t284], 400);
    drop(t364);
    drop(t284);
    // 155 CONV_2D  [1, 20, 20, 256]
    let t134 = coefficients(blob, 21732812, 196608);
    let t45 = coefficients(blob, 35504932, 256);
    let t366 = conv(&t365, &t134, &t45, [20, 20, 768], 1, 1);
    drop(t365);
    drop(t134);
    drop(t45);
    // 156 LOGISTIC  [1, 20, 20, 256]
    let t367 = logistic(&t366);
    // 157 MUL  [1, 20, 20, 256]
    let t368 = pair(&t366, &t367, |x, y| x * y);
    drop(t366);
    drop(t367);
    // 158 SPLIT_V  [1, 20, 20, 128], [1, 20, 20, 128]
    let [t369, t370] = split(&t368, [128, 128]);
    drop(t368);
    // 159 CONV_2D  [1, 20, 20, 64]
    let t133 = coefficients(blob, 22519256, 73728);
    let t44 = coefficients(blob, 35505968, 64);
    let t371 = conv(&t370, &t133, &t44, [20, 20, 128], 3, 1);
    drop(t133);
    drop(t44);
    // 160 LOGISTIC  [1, 20, 20, 64]
    let t372 = logistic(&t371);
    // 161 MUL  [1, 20, 20, 64]
    let t373 = pair(&t371, &t372, |x, y| x * y);
    drop(t371);
    drop(t372);
    // 162 CONV_2D  [1, 20, 20, 128]
    let t132 = coefficients(blob, 22814180, 73728);
    let t43 = coefficients(blob, 35506236, 128);
    let t374 = conv(&t373, &t132, &t43, [20, 20, 64], 3, 1);
    drop(t373);
    drop(t132);
    drop(t43);
    // 163 LOGISTIC  [1, 20, 20, 128]
    let t375 = logistic(&t374);
    // 164 MUL  [1, 20, 20, 128]
    let t376 = pair(&t374, &t375, |x, y| x * y);
    drop(t374);
    drop(t375);
    // 165 ADD  [1, 20, 20, 128]
    let t377 = pair(&t370, &t376, |x, y| x + y);
    drop(t376);
    // 166 CONCATENATION  [1, 20, 20, 384]
    let t378 = concat(&[&t369, &t370, &t377], 400);
    drop(t369);
    drop(t370);
    drop(t377);
    // 167 CONV_2D  [1, 20, 20, 256]
    let t131 = coefficients(blob, 23109104, 98304);
    let t42 = coefficients(blob, 35506760, 256);
    let t379 = conv(&t378, &t131, &t42, [20, 20, 384], 1, 1);
    drop(t378);
    drop(t131);
    drop(t42);
    // 168 LOGISTIC  [1, 20, 20, 256]
    let t380 = logistic(&t379);
    // 169 MUL  [1, 20, 20, 256]
    let t381 = pair(&t379, &t380, |x, y| x * y);
    drop(t379);
    drop(t380);
    // 170 RESIZE_NEAREST_NEIGHBOR  [1, 40, 40, 256]
    let t382 = upsample2(&t381, [20, 20, 256]);
    // 171 CONCATENATION  [1, 40, 40, 512]
    let t383 = concat(&[&t382, &t247], 1600);
    drop(t382);
    drop(t247);
    // 172 CONV_2D  [1, 40, 40, 128]
    let t130 = coefficients(blob, 23502332, 65536);
    let t41 = coefficients(blob, 35507796, 128);
    let t384 = conv(&t383, &t130, &t41, [40, 40, 512], 1, 1);
    drop(t383);
    drop(t130);
    drop(t41);
    // 173 LOGISTIC  [1, 40, 40, 128]
    let t385 = logistic(&t384);
    // 174 MUL  [1, 40, 40, 128]
    let t386 = pair(&t384, &t385, |x, y| x * y);
    drop(t384);
    drop(t385);
    // 175 SPLIT_V  [1, 40, 40, 64], [1, 40, 40, 64]
    let [t387, t388] = split(&t386, [64, 64]);
    drop(t386);
    // 176 CONV_2D  [1, 40, 40, 32]
    let t129 = coefficients(blob, 23764488, 18432);
    let t40 = coefficients(blob, 35508320, 32);
    let t389 = conv(&t388, &t129, &t40, [40, 40, 64], 3, 1);
    drop(t129);
    drop(t40);
    // 177 LOGISTIC  [1, 40, 40, 32]
    let t390 = logistic(&t389);
    // 178 MUL  [1, 40, 40, 32]
    let t391 = pair(&t389, &t390, |x, y| x * y);
    drop(t389);
    drop(t390);
    // 179 CONV_2D  [1, 40, 40, 64]
    let t128 = coefficients(blob, 23838228, 18432);
    let t39 = coefficients(blob, 35508460, 64);
    let t392 = conv(&t391, &t128, &t39, [40, 40, 32], 3, 1);
    drop(t391);
    drop(t128);
    drop(t39);
    // 180 LOGISTIC  [1, 40, 40, 64]
    let t393 = logistic(&t392);
    // 181 MUL  [1, 40, 40, 64]
    let t394 = pair(&t392, &t393, |x, y| x * y);
    drop(t392);
    drop(t393);
    // 182 ADD  [1, 40, 40, 64]
    let t395 = pair(&t388, &t394, |x, y| x + y);
    drop(t394);
    // 183 CONCATENATION  [1, 40, 40, 192]
    let t396 = concat(&[&t387, &t388, &t395], 1600);
    drop(t387);
    drop(t388);
    drop(t395);
    // 184 CONV_2D  [1, 40, 40, 128]
    let t127 = coefficients(blob, 23911968, 24576);
    let t38 = coefficients(blob, 35508728, 128);
    let t397 = conv(&t396, &t127, &t38, [40, 40, 192], 1, 1);
    drop(t396);
    drop(t127);
    drop(t38);
    // 185 LOGISTIC  [1, 40, 40, 128]
    let t398 = logistic(&t397);
    // 186 MUL  [1, 40, 40, 128]
    let t399 = pair(&t397, &t398, |x, y| x * y);
    drop(t397);
    drop(t398);
    // 187 DEPTHWISE_CONV_2D  [1, 40, 40, 128]
    let t126 = coefficients(blob, 24010284, 1152);
    let t37 = coefficients(blob, 35509252, 128);
    let t400 = depthwise(&t399, &t126, &t37, [40, 40, 128]);
    drop(t126);
    drop(t37);
    // 188 LOGISTIC  [1, 40, 40, 128]
    let t401 = logistic(&t400);
    // 189 MUL  [1, 40, 40, 128]
    let t402 = pair(&t400, &t401, |x, y| x * y);
    drop(t400);
    drop(t401);
    // 190 CONV_2D  [1, 40, 40, 128]
    let t125 = coefficients(blob, 24014904, 16384);
    let t36 = coefficients(blob, 35509776, 128);
    let t403 = conv(&t402, &t125, &t36, [40, 40, 128], 1, 1);
    drop(t402);
    drop(t125);
    drop(t36);
    // 191 LOGISTIC  [1, 40, 40, 128]
    let t404 = logistic(&t403);
    // 192 MUL  [1, 40, 40, 128]
    let t405 = pair(&t403, &t404, |x, y| x * y);
    drop(t403);
    drop(t404);
    // 193 DEPTHWISE_CONV_2D  [1, 40, 40, 128]
    let t124 = coefficients(blob, 24080452, 1152);
    let t35 = coefficients(blob, 35510300, 128);
    let t406 = depthwise(&t405, &t124, &t35, [40, 40, 128]);
    drop(t405);
    drop(t124);
    drop(t35);
    // 194 LOGISTIC  [1, 40, 40, 128]
    let t407 = logistic(&t406);
    // 195 MUL  [1, 40, 40, 128]
    let t408 = pair(&t406, &t407, |x, y| x * y);
    drop(t406);
    drop(t407);
    // 196 CONV_2D  [1, 40, 40, 128]
    let t123 = coefficients(blob, 24085072, 16384);
    let t34 = coefficients(blob, 35510824, 128);
    let t409 = conv(&t408, &t123, &t34, [40, 40, 128], 1, 1);
    drop(t408);
    drop(t123);
    drop(t34);
    // 197 LOGISTIC  [1, 40, 40, 128]
    let t410 = logistic(&t409);
    // 198 MUL  [1, 40, 40, 128]
    let t411 = pair(&t409, &t410, |x, y| x * y);
    drop(t409);
    drop(t410);
    // 199 CONV_2D  [1, 40, 40, 7]
    let t122 = coefficients(blob, 24150620, 896);
    let t33 = coefficients(blob, 35511348, 7);
    let t412 = conv(&t411, &t122, &t33, [40, 40, 128], 1, 1);
    drop(t411);
    drop(t122);
    drop(t33);
    // 200 PAD  [1, 42, 42, 128]
    let t413 = pad(&t399, [40, 40, 128]);
    // 201 CONV_2D  [1, 20, 20, 128]
    let t121 = coefficients(blob, 24154216, 147456);
    let t32 = coefficients(blob, 35511388, 128);
    let t414 = conv(&t413, &t121, &t32, [42, 42, 128], 3, 2);
    drop(t413);
    drop(t121);
    drop(t32);
    // 202 LOGISTIC  [1, 20, 20, 128]
    let t415 = logistic(&t414);
    // 203 MUL  [1, 20, 20, 128]
    let t416 = pair(&t414, &t415, |x, y| x * y);
    drop(t414);
    drop(t415);
    // 204 CONCATENATION  [1, 20, 20, 384]
    let t417 = concat(&[&t416, &t381], 400);
    drop(t416);
    drop(t381);
    // 205 CONV_2D  [1, 20, 20, 256]
    let t120 = coefficients(blob, 24744052, 98304);
    let t31 = coefficients(blob, 35511912, 256);
    let t418 = conv(&t417, &t120, &t31, [20, 20, 384], 1, 1);
    drop(t417);
    drop(t120);
    drop(t31);
    // 206 LOGISTIC  [1, 20, 20, 256]
    let t419 = logistic(&t418);
    // 207 MUL  [1, 20, 20, 256]
    let t420 = pair(&t418, &t419, |x, y| x * y);
    drop(t418);
    drop(t419);
    // 208 SPLIT_V  [1, 20, 20, 128], [1, 20, 20, 128]
    let [t421, t422] = split(&t420, [128, 128]);
    drop(t420);
    // 209 CONV_2D  [1, 20, 20, 64]
    let t119 = coefficients(blob, 25137280, 73728);
    let t30 = coefficients(blob, 35512948, 64);
    let t423 = conv(&t422, &t119, &t30, [20, 20, 128], 3, 1);
    drop(t119);
    drop(t30);
    // 210 LOGISTIC  [1, 20, 20, 64]
    let t424 = logistic(&t423);
    // 211 MUL  [1, 20, 20, 64]
    let t425 = pair(&t423, &t424, |x, y| x * y);
    drop(t423);
    drop(t424);
    // 212 CONV_2D  [1, 20, 20, 128]
    let t118 = coefficients(blob, 25432204, 73728);
    let t29 = coefficients(blob, 35513216, 128);
    let t426 = conv(&t425, &t118, &t29, [20, 20, 64], 3, 1);
    drop(t425);
    drop(t118);
    drop(t29);
    // 213 LOGISTIC  [1, 20, 20, 128]
    let t427 = logistic(&t426);
    // 214 MUL  [1, 20, 20, 128]
    let t428 = pair(&t426, &t427, |x, y| x * y);
    drop(t426);
    drop(t427);
    // 215 ADD  [1, 20, 20, 128]
    let t429 = pair(&t422, &t428, |x, y| x + y);
    drop(t428);
    // 216 CONCATENATION  [1, 20, 20, 384]
    let t430 = concat(&[&t421, &t422, &t429], 400);
    drop(t421);
    drop(t422);
    drop(t429);
    // 217 CONV_2D  [1, 20, 20, 256]
    let t117 = coefficients(blob, 25727128, 98304);
    let t28 = coefficients(blob, 35513740, 256);
    let t431 = conv(&t430, &t117, &t28, [20, 20, 384], 1, 1);
    drop(t430);
    drop(t117);
    drop(t28);
    // 218 LOGISTIC  [1, 20, 20, 256]
    let t432 = logistic(&t431);
    // 219 MUL  [1, 20, 20, 256]
    let t433 = pair(&t431, &t432, |x, y| x * y);
    drop(t431);
    drop(t432);
    // 220 DEPTHWISE_CONV_2D  [1, 20, 20, 256]
    let t116 = coefficients(blob, 26120356, 2304);
    let t27 = coefficients(blob, 35514776, 256);
    let t434 = depthwise(&t433, &t116, &t27, [20, 20, 256]);
    drop(t116);
    drop(t27);
    // 221 LOGISTIC  [1, 20, 20, 256]
    let t435 = logistic(&t434);
    // 222 MUL  [1, 20, 20, 256]
    let t436 = pair(&t434, &t435, |x, y| x * y);
    drop(t434);
    drop(t435);
    // 223 CONV_2D  [1, 20, 20, 128]
    let t115 = coefficients(blob, 26129584, 32768);
    let t26 = coefficients(blob, 35515812, 128);
    let t437 = conv(&t436, &t115, &t26, [20, 20, 256], 1, 1);
    drop(t436);
    drop(t115);
    drop(t26);
    // 224 LOGISTIC  [1, 20, 20, 128]
    let t438 = logistic(&t437);
    // 225 MUL  [1, 20, 20, 128]
    let t439 = pair(&t437, &t438, |x, y| x * y);
    drop(t437);
    drop(t438);
    // 226 DEPTHWISE_CONV_2D  [1, 20, 20, 128]
    let t114 = coefficients(blob, 26260668, 1152);
    let t25 = coefficients(blob, 35516336, 128);
    let t440 = depthwise(&t439, &t114, &t25, [20, 20, 128]);
    drop(t439);
    drop(t114);
    drop(t25);
    // 227 LOGISTIC  [1, 20, 20, 128]
    let t441 = logistic(&t440);
    // 228 MUL  [1, 20, 20, 128]
    let t442 = pair(&t440, &t441, |x, y| x * y);
    drop(t440);
    drop(t441);
    // 229 CONV_2D  [1, 20, 20, 128]
    let t113 = coefficients(blob, 26265288, 16384);
    let t24 = coefficients(blob, 35516860, 128);
    let t443 = conv(&t442, &t113, &t24, [20, 20, 128], 1, 1);
    drop(t442);
    drop(t113);
    drop(t24);
    // 230 LOGISTIC  [1, 20, 20, 128]
    let t444 = logistic(&t443);
    // 231 MUL  [1, 20, 20, 128]
    let t445 = pair(&t443, &t444, |x, y| x * y);
    drop(t443);
    drop(t444);
    // 232 CONV_2D  [1, 20, 20, 7]
    let t112 = coefficients(blob, 26330836, 896);
    let t23 = coefficients(blob, 35517384, 7);
    let t446 = conv(&t445, &t112, &t23, [20, 20, 128], 1, 1);
    drop(t445);
    drop(t112);
    drop(t23);
    // 233 PAD  [1, 22, 22, 256]
    let t447 = pad(&t433, [20, 20, 256]);
    // 234 CONV_2D  [1, 10, 10, 256]
    let t111 = coefficients(blob, 26334432, 589824);
    let t22 = coefficients(blob, 35517424, 256);
    let t448 = conv(&t447, &t111, &t22, [22, 22, 256], 3, 2);
    drop(t447);
    drop(t111);
    drop(t22);
    // 235 LOGISTIC  [1, 10, 10, 256]
    let t449 = logistic(&t448);
    // 236 MUL  [1, 10, 10, 256]
    let t450 = pair(&t448, &t449, |x, y| x * y);
    drop(t448);
    drop(t449);
    // 237 CONCATENATION  [1, 10, 10, 768]
    let t451 = concat(&[&t450, &t363], 100);
    drop(t450);
    drop(t363);
    // 238 CONV_2D  [1, 10, 10, 512]
    let t110 = coefficients(blob, 28693740, 393216);
    let t21 = coefficients(blob, 35518460, 512);
    let t452 = conv(&t451, &t110, &t21, [10, 10, 768], 1, 1);
    drop(t451);
    drop(t110);
    drop(t21);
    // 239 LOGISTIC  [1, 10, 10, 512]
    let t453 = logistic(&t452);
    // 240 MUL  [1, 10, 10, 512]
    let t454 = pair(&t452, &t453, |x, y| x * y);
    drop(t452);
    drop(t453);
    // 241 SPLIT_V  [1, 10, 10, 256], [1, 10, 10, 256]
    let [t455, t456] = split(&t454, [256, 256]);
    drop(t454);
    // 242 CONV_2D  [1, 10, 10, 128]
    let t109 = coefficients(blob, 30266616, 32768);
    let t170 = coefficients(blob, 161308, 128);
    let t457 = conv(&t456, &t109, &t170, [10, 10, 256], 1, 1);
    drop(t109);
    drop(t170);
    // 243 ADD  [1, 10, 10, 128]
    let t180 = coefficients(blob, 12884, 128);
    let t458 = pair(&t457, &t180, |x, y| x + y);
    drop(t180);
    // 244 LOGISTIC  [1, 10, 10, 128]
    let t459 = logistic(&t458);
    // 245 MUL  [1, 10, 10, 128]
    let t460 = pair(&t458, &t459, |x, y| x * y);
    drop(t458);
    drop(t459);
    // 246 CONV_2D  [1, 10, 10, 128]
    let t108 = coefficients(blob, 30397700, 147456);
    let t20 = coefficients(blob, 35520520, 128);
    let t461 = conv(&t460, &t108, &t20, [10, 10, 128], 3, 1);
    drop(t20);
    // 247 LOGISTIC  [1, 10, 10, 128]
    let t462 = logistic(&t461);
    // 248 MUL  [1, 10, 10, 128]
    let t463 = pair(&t461, &t462, |x, y| x * y);
    drop(t461);
    drop(t462);
    // 249 CONV_2D  [1, 10, 10, 128]
    let t19 = coefficients(blob, 35521044, 128);
    let t464 = conv(&t463, &t108, &t19, [10, 10, 128], 3, 1);
    drop(t463);
    drop(t19);
    // 250 LOGISTIC  [1, 10, 10, 128]
    let t465 = logistic(&t464);
    // 251 MUL  [1, 10, 10, 128]
    let t466 = pair(&t464, &t465, |x, y| x * y);
    drop(t464);
    drop(t465);
    // 252 ADD  [1, 10, 10, 128]
    let t467 = pair(&t460, &t466, |x, y| x + y);
    drop(t460);
    drop(t466);
    // 253 CONV_2D  [1, 10, 10, 128]
    let t18 = coefficients(blob, 35521568, 128);
    let t468 = conv(&t467, &t108, &t18, [10, 10, 128], 3, 1);
    drop(t18);
    // 254 LOGISTIC  [1, 10, 10, 128]
    let t469 = logistic(&t468);
    // 255 MUL  [1, 10, 10, 128]
    let t470 = pair(&t468, &t469, |x, y| x * y);
    drop(t468);
    drop(t469);
    // 256 CONV_2D  [1, 10, 10, 128]
    let t17 = coefficients(blob, 35522092, 128);
    let t471 = conv(&t470, &t108, &t17, [10, 10, 128], 3, 1);
    drop(t470);
    drop(t108);
    drop(t17);
    // 257 LOGISTIC  [1, 10, 10, 128]
    let t472 = logistic(&t471);
    // 258 MUL  [1, 10, 10, 128]
    let t473 = pair(&t471, &t472, |x, y| x * y);
    drop(t471);
    drop(t472);
    // 259 ADD  [1, 10, 10, 128]
    let t474 = pair(&t467, &t473, |x, y| x + y);
    drop(t467);
    drop(t473);
    // 260 ADD  [1, 10, 10, 128]
    let t179 = coefficients(blob, 13408, 128);
    let t475 = pair(&t457, &t179, |x, y| x + y);
    drop(t457);
    drop(t179);
    // 261 LOGISTIC  [1, 10, 10, 128]
    let t476 = logistic(&t475);
    // 262 MUL  [1, 10, 10, 128]
    let t477 = pair(&t475, &t476, |x, y| x * y);
    drop(t475);
    drop(t476);
    // 263 CONCATENATION  [1, 10, 10, 256]
    let t478 = concat(&[&t474, &t477], 100);
    drop(t474);
    drop(t477);
    // 264 CONV_2D  [1, 10, 10, 256]
    let t107 = coefficients(blob, 32578860, 65536);
    let t16 = coefficients(blob, 35522616, 256);
    let t479 = conv(&t478, &t107, &t16, [10, 10, 256], 1, 1);
    drop(t478);
    drop(t107);
    drop(t16);
    // 265 LOGISTIC  [1, 10, 10, 256]
    let t480 = logistic(&t479);
    // 266 MUL  [1, 10, 10, 256]
    let t481 = pair(&t479, &t480, |x, y| x * y);
    drop(t479);
    drop(t480);
    // 267 CONCATENATION  [1, 10, 10, 768]
    let t482 = concat(&[&t455, &t456, &t481], 100);
    drop(t455);
    drop(t456);
    drop(t481);
    // 268 CONV_2D  [1, 10, 10, 512]
    let t106 = coefficients(blob, 30987540, 393216);
    let t15 = coefficients(blob, 35523652, 512);
    let t483 = conv(&t482, &t106, &t15, [10, 10, 768], 1, 1);
    drop(t482);
    drop(t106);
    drop(t15);
    // 269 LOGISTIC  [1, 10, 10, 512]
    let t484 = logistic(&t483);
    // 270 MUL  [1, 10, 10, 512]
    let t485 = pair(&t483, &t484, |x, y| x * y);
    drop(t483);
    drop(t484);
    // 271 DEPTHWISE_CONV_2D  [1, 10, 10, 512]
    let t105 = coefficients(blob, 32560416, 4608);
    let t14 = coefficients(blob, 35525712, 512);
    let t486 = depthwise(&t485, &t105, &t14, [10, 10, 512]);
    drop(t105);
    drop(t14);
    // 272 LOGISTIC  [1, 10, 10, 512]
    let t487 = logistic(&t486);
    // 273 MUL  [1, 10, 10, 512]
    let t488 = pair(&t486, &t487, |x, y| x * y);
    drop(t486);
    drop(t487);
    // 274 CONV_2D  [1, 10, 10, 128]
    let t104 = coefficients(blob, 32578860, 65536);
    let t13 = coefficients(blob, 35527772, 128);
    let t489 = conv(&t488, &t104, &t13, [10, 10, 512], 1, 1);
    drop(t488);
    drop(t104);
    drop(t13);
    // 275 LOGISTIC  [1, 10, 10, 128]
    let t490 = logistic(&t489);
    // 276 MUL  [1, 10, 10, 128]
    let t491 = pair(&t489, &t490, |x, y| x * y);
    drop(t489);
    drop(t490);
    // 277 DEPTHWISE_CONV_2D  [1, 10, 10, 128]
    let t103 = coefficients(blob, 32841016, 1152);
    let t12 = coefficients(blob, 35528296, 128);
    let t492 = depthwise(&t491, &t103, &t12, [10, 10, 128]);
    drop(t491);
    drop(t103);
    drop(t12);
    // 278 LOGISTIC  [1, 10, 10, 128]
    let t493 = logistic(&t492);
    // 279 MUL  [1, 10, 10, 128]
    let t494 = pair(&t492, &t493, |x, y| x * y);
    drop(t492);
    drop(t493);
    // 280 CONV_2D  [1, 10, 10, 128]
    let t102 = coefficients(blob, 32845636, 16384);
    let t11 = coefficients(blob, 35528820, 128);
    let t495 = conv(&t494, &t102, &t11, [10, 10, 128], 1, 1);
    drop(t494);
    drop(t102);
    drop(t11);
    // 281 LOGISTIC  [1, 10, 10, 128]
    let t496 = logistic(&t495);
    // 282 MUL  [1, 10, 10, 128]
    let t497 = pair(&t495, &t496, |x, y| x * y);
    drop(t495);
    drop(t496);
    // 283 CONV_2D  [1, 10, 10, 7]
    let t101 = coefficients(blob, 32911184, 896);
    let t10 = coefficients(blob, 35529344, 7);
    let t498 = conv(&t497, &t101, &t10, [10, 10, 128], 1, 1);
    drop(t497);
    drop(t101);
    drop(t10);
    // 284 CONV_2D  [1, 10, 10, 64]
    let t100 = coefficients(blob, 32914780, 294912);
    let t9 = coefficients(blob, 35529384, 64);
    let t499 = conv(&t485, &t100, &t9, [10, 10, 512], 3, 1);
    drop(t485);
    drop(t100);
    drop(t9);
    // 285 LOGISTIC  [1, 10, 10, 64]
    let t500 = logistic(&t499);
    // 286 MUL  [1, 10, 10, 64]
    let t501 = pair(&t499, &t500, |x, y| x * y);
    drop(t499);
    drop(t500);
    // 287 CONV_2D  [1, 10, 10, 64]
    let t99 = coefficients(blob, 34094440, 36864);
    let t8 = coefficients(blob, 35529652, 64);
    let t502 = conv(&t501, &t99, &t8, [10, 10, 64], 3, 1);
    drop(t501);
    drop(t99);
    drop(t8);
    // 288 LOGISTIC  [1, 10, 10, 64]
    let t503 = logistic(&t502);
    // 289 MUL  [1, 10, 10, 64]
    let t504 = pair(&t502, &t503, |x, y| x * y);
    drop(t502);
    drop(t503);
    // 290 CONV_2D  [1, 10, 10, 64]
    let t98 = coefficients(blob, 34241908, 4096);
    let t7 = coefficients(blob, 35529920, 64);
    let t505 = conv(&t504, &t98, &t7, [10, 10, 64], 1, 1);
    drop(t504);
    drop(t98);
    drop(t7);
    // 291 CONCATENATION  [1, 10, 10, 71]
    let t506 = concat(&[&t505, &t498], 100);
    drop(t505);
    drop(t498);
    // 292 TRANSPOSE  [1, 71, 10, 10]
    let t507 = transpose(&t506, [1, 10, 10, 71], [0, 3, 1, 2]);
    drop(t506);
    // 293 RESHAPE  [1, 71, 100]
    let t508 = t507;
    // 294 CONV_2D  [1, 20, 20, 64]
    let t97 = coefficients(blob, 34258304, 147456);
    let t6 = coefficients(blob, 35530188, 64);
    let t509 = conv(&t433, &t97, &t6, [20, 20, 256], 3, 1);
    drop(t433);
    drop(t97);
    drop(t6);
    // 295 LOGISTIC  [1, 20, 20, 64]
    let t510 = logistic(&t509);
    // 296 MUL  [1, 20, 20, 64]
    let t511 = pair(&t509, &t510, |x, y| x * y);
    drop(t509);
    drop(t510);
    // 297 CONV_2D  [1, 20, 20, 64]
    let t96 = coefficients(blob, 34848140, 36864);
    let t5 = coefficients(blob, 35530456, 64);
    let t512 = conv(&t511, &t96, &t5, [20, 20, 64], 3, 1);
    drop(t511);
    drop(t96);
    drop(t5);
    // 298 LOGISTIC  [1, 20, 20, 64]
    let t513 = logistic(&t512);
    // 299 MUL  [1, 20, 20, 64]
    let t514 = pair(&t512, &t513, |x, y| x * y);
    drop(t512);
    drop(t513);
    // 300 CONV_2D  [1, 20, 20, 64]
    let t95 = coefficients(blob, 34995608, 4096);
    let t4 = coefficients(blob, 35530724, 64);
    let t515 = conv(&t514, &t95, &t4, [20, 20, 64], 1, 1);
    drop(t514);
    drop(t95);
    drop(t4);
    // 301 CONCATENATION  [1, 20, 20, 71]
    let t516 = concat(&[&t515, &t446], 400);
    drop(t515);
    drop(t446);
    // 302 TRANSPOSE  [1, 71, 20, 20]
    let t517 = transpose(&t516, [1, 20, 20, 71], [0, 3, 1, 2]);
    drop(t516);
    // 303 RESHAPE  [1, 71, 400]
    let t518 = t517;
    // 304 CONV_2D  [1, 40, 40, 64]
    let t94 = coefficients(blob, 35012004, 73728);
    let t3 = coefficients(blob, 35530992, 64);
    let t519 = conv(&t399, &t94, &t3, [40, 40, 128], 3, 1);
    drop(t399);
    drop(t94);
    drop(t3);
    // 305 LOGISTIC  [1, 40, 40, 64]
    let t520 = logistic(&t519);
    // 306 MUL  [1, 40, 40, 64]
    let t521 = pair(&t519, &t520, |x, y| x * y);
    drop(t519);
    drop(t520);
    // 307 CONV_2D  [1, 40, 40, 64]
    let t93 = coefficients(blob, 35306928, 36864);
    let t2 = coefficients(blob, 35531260, 64);
    let t522 = conv(&t521, &t93, &t2, [40, 40, 64], 3, 1);
    drop(t521);
    drop(t93);
    drop(t2);
    // 308 LOGISTIC  [1, 40, 40, 64]
    let t523 = logistic(&t522);
    // 309 MUL  [1, 40, 40, 64]
    let t524 = pair(&t522, &t523, |x, y| x * y);
    drop(t522);
    drop(t523);
    // 310 CONV_2D  [1, 40, 40, 64]
    let t92 = coefficients(blob, 35454396, 4096);
    let t1 = coefficients(blob, 35531528, 64);
    let t525 = conv(&t524, &t92, &t1, [40, 40, 64], 1, 1);
    drop(t524);
    drop(t92);
    drop(t1);
    // 311 CONCATENATION  [1, 40, 40, 71]
    let t526 = concat(&[&t525, &t412], 1600);
    drop(t525);
    drop(t412);
    // 312 TRANSPOSE  [1, 71, 40, 40]
    let t527 = transpose(&t526, [1, 40, 40, 71], [0, 3, 1, 2]);
    drop(t526);
    // 313 RESHAPE  [1, 71, 1600]
    let t528 = t527;
    // 314 CONCATENATION  [1, 71, 2100]
    let t529 = concat(&[&t528, &t518, &t508], 71);
    drop(t528);
    drop(t518);
    drop(t508);
    // 315 SPLIT_V  [1, 64, 2100], [1, 7, 2100]
    let [t530, t531] = split(&t529, [134400, 14700]);
    drop(t529);
    // 316 LOGISTIC  [1, 7, 2100]
    let t532 = logistic(&t531);
    drop(t531);
    // 317 RESHAPE  [1, 4, 16, 2100]
    let t533 = t530;
    // 318 TRANSPOSE  [1, 2100, 4, 16]
    let t534 = transpose(&t533, [1, 4, 16, 2100], [0, 3, 1, 2]);
    drop(t533);
    // 319 SOFTMAX  [1, 2100, 4, 16]
    let t535 = softmax(&t534, 16);
    drop(t534);
    // 320 TRANSPOSE  [1, 4, 2100, 16]
    let t536 = transpose(&t535, [1, 2100, 4, 16], [0, 2, 1, 3]);
    drop(t535);
    // 321 CONV_2D  [1, 4, 2100, 1]
    let t90 = coefficients(blob, 35470808, 16);
    let t91 = coefficients(blob, 35470792, 1);
    let t537 = conv(&t536, &t90, &t91, [4, 2100, 16], 1, 1);
    drop(t536);
    drop(t90);
    drop(t91);
    // 322 RESHAPE  [1, 4, 2100]
    let t538 = t537;
    // 323 STRIDED_SLICE  [1, 2, 2100]
    let t539 = t538[4200..8400].to_vec();
    // 324 ADD  [1, 2, 2100]
    let t177 = coefficients(blob, 13976, 4200);
    let t540 = pair(&t539, &t177, |x, y| x + y);
    drop(t539);
    // 325 STRIDED_SLICE  [1, 2, 2100]
    let t541 = t538[0..4200].to_vec();
    drop(t538);
    // 326 SUB  [1, 2, 2100]
    let t542 = pair(&t177, &t541, |x, y| x - y);
    drop(t177);
    drop(t541);
    // 327 ADD  [1, 2, 2100]
    let t543 = pair(&t542, &t540, |x, y| x + y);
    // 328 MUL  [1, 2, 2100]
    let t181 = coefficients(blob, 12868, 1);
    let t544 = pair(&t543, &t181, |x, y| x * y);
    drop(t543);
    drop(t181);
    // 329 SUB  [1, 2, 2100]
    let t545 = pair(&t540, &t542, |x, y| x - y);
    drop(t540);
    drop(t542);
    // 330 CONCATENATION  [1, 4, 2100]
    let t546 = concat(&[&t544, &t545], 1);
    drop(t544);
    drop(t545);
    // 331 MUL  [1, 4, 2100]
    let t190 = coefficients(blob, 4296, 2100);
    let t547 = pair(&t546, &t190, |x, y| x * y);
    drop(t546);
    drop(t190);
    // 332 CONCATENATION  [1, 11, 2100]
    let t548 = concat(&[&t547, &t532], 1);
    drop(t547);
    drop(t532);
    t548
}
