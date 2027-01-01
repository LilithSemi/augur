//! Checks the Qwen tokenizer against ids and pieces from Hugging Face `tokenizers`. The
//! vocabulary is a small one trained on the sample texts, with the pre-tokenizer of the real
//! model.

const std = @import("std");
const HfBpe = @import("HfBpe.zig");
const pretokenize = @import("pretokenize_qwen.zig");

const testing = std.testing;

const Case = struct { text: []const u8, ids: []const u32, pieces: []const u8 };

const mini_json =
    \\{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":600,"content":"<|endoftext|>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":601,"content":"<|im_start|>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":602,"content":"<|im_end|>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":603,"content":"<tool_call>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":false},{"id":604,"content":"</tool_call>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":false},{"id":605,"content":"<tool_response>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":false},{"id":606,"content":"</tool_response>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":false},{"id":607,"content":"<think>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":false},{"id":608,"content":"</think>","single_word":false,
    \\"lstrip":false,"rstrip":false,"normalized":false,"special":false}],"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence",
    \\"pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
    \\"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
    \\"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
    \\"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,
    \\"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"!":0,"\"":1,"#":2,"$":3,"%":4,"&":5,"'":6,
    \\"(":7,")":8,"*":9,"+":10,",":11,"-":12,".":13,"/":14,"0":15,"1":16,"2":17,"3":18,"4":19,"5":20,"6":21,"7":22,"8":23,
    \\"9":24,":":25,";":26,"<":27,"=":28,">":29,"?":30,"@":31,"A":32,"B":33,"C":34,"D":35,"E":36,"F":37,"G":38,"H":39,
    \\"I":40,"J":41,"K":42,"L":43,"M":44,"N":45,"O":46,"P":47,"Q":48,"R":49,"S":50,"T":51,"U":52,"V":53,"W":54,"X":55,
    \\"Y":56,"Z":57,"[":58,"\\":59,"]":60,"^":61,"_":62,"`":63,"a":64,"b":65,"c":66,"d":67,"e":68,"f":69,"g":70,"h":71,
    \\"i":72,"j":73,"k":74,"l":75,"m":76,"n":77,"o":78,"p":79,"q":80,"r":81,"s":82,"t":83,"u":84,"v":85,"w":86,"x":87,
    \\"y":88,"z":89,"{":90,"|":91,"}":92,"~":93,"\u00a1":94,"\u00a2":95,"\u00a3":96,"\u00a4":97,"\u00a5":98,"\u00a6":99,
    \\"\u00a7":100,"\u00a8":101,"\u00a9":102,"\u00aa":103,"\u00ab":104,"\u00ac":105,"\u00ae":106,"\u00af":107,"\u00b0":108,
    \\"\u00b1":109,"\u00b2":110,"\u00b3":111,"\u00b4":112,"\u00b5":113,"\u00b6":114,"\u00b7":115,"\u00b8":116,"\u00b9":117,
    \\"\u00ba":118,"\u00bb":119,"\u00bc":120,"\u00bd":121,"\u00be":122,"\u00bf":123,"\u00c0":124,"\u00c1":125,"\u00c2":126,
    \\"\u00c3":127,"\u00c4":128,"\u00c5":129,"\u00c6":130,"\u00c7":131,"\u00c8":132,"\u00c9":133,"\u00ca":134,"\u00cb":135,
    \\"\u00cc":136,"\u00cd":137,"\u00ce":138,"\u00cf":139,"\u00d0":140,"\u00d1":141,"\u00d2":142,"\u00d3":143,"\u00d4":144,
    \\"\u00d5":145,"\u00d6":146,"\u00d7":147,"\u00d8":148,"\u00d9":149,"\u00da":150,"\u00db":151,"\u00dc":152,"\u00dd":153,
    \\"\u00de":154,"\u00df":155,"\u00e0":156,"\u00e1":157,"\u00e2":158,"\u00e3":159,"\u00e4":160,"\u00e5":161,"\u00e6":162,
    \\"\u00e7":163,"\u00e8":164,"\u00e9":165,"\u00ea":166,"\u00eb":167,"\u00ec":168,"\u00ed":169,"\u00ee":170,"\u00ef":171,
    \\"\u00f0":172,"\u00f1":173,"\u00f2":174,"\u00f3":175,"\u00f4":176,"\u00f5":177,"\u00f6":178,"\u00f7":179,"\u00f8":180,
    \\"\u00f9":181,"\u00fa":182,"\u00fb":183,"\u00fc":184,"\u00fd":185,"\u00fe":186,"\u00ff":187,"\u0100":188,"\u0101":189,
    \\"\u0102":190,"\u0103":191,"\u0104":192,"\u0105":193,"\u0106":194,"\u0107":195,"\u0108":196,"\u0109":197,"\u010a":198,
    \\"\u010b":199,"\u010c":200,"\u010d":201,"\u010e":202,"\u010f":203,"\u0110":204,"\u0111":205,"\u0112":206,"\u0113":207,
    \\"\u0114":208,"\u0115":209,"\u0116":210,"\u0117":211,"\u0118":212,"\u0119":213,"\u011a":214,"\u011b":215,"\u011c":216,
    \\"\u011d":217,"\u011e":218,"\u011f":219,"\u0120":220,"\u0121":221,"\u0122":222,"\u0123":223,"\u0124":224,"\u0125":225,
    \\"\u0126":226,"\u0127":227,"\u0128":228,"\u0129":229,"\u012a":230,"\u012b":231,"\u012c":232,"\u012d":233,"\u012e":234,
    \\"\u012f":235,"\u0130":236,"\u0131":237,"\u0132":238,"\u0133":239,"\u0134":240,"\u0135":241,"\u0136":242,"\u0137":243,
    \\"\u0138":244,"\u0139":245,"\u013a":246,"\u013b":247,"\u013c":248,"\u013d":249,"\u013e":250,"\u013f":251,"\u0140":252,
    \\"\u0141":253,"\u0142":254,"\u0143":255,"in":256,"\u0120\u0120":257,"\u00e0\u00b8":258,"th":259,"\u010a\u010a":260,
    \\"\u00e0\u00a4":261,"\u00f0\u0141":262,"lin":263,"on":264,"an":265,"ll":266,"te":267,"ar":268,"es":269,"\u0120=":270,
    \\"line":271,"\u0120i":272,"\u0120\u0120\u0120":273,"er":274,"or":275,"\u00e3\u0123":276,"</":277,"<|":278,">\u010a":279,
    \\"``":280,"en":281,"qu":282,"ra":283,"sp":284,"st":285,"\u00e3\u0122":286,"\u010d\u010a":287,"\u0120d":288,"\u0120an":289,
    \\"ink":290,"think":291,"xt":292,"\u0120t":293,"\u0120w":294,"\u0120th":295,"llo":296,"++":297,"--":298,"==":299,
    \\"ac":300,"as":301,"ca":302,"ct":303,"im":304,"le":305,"nct":306,"oo":307,"unct":308,"|>":309,"\u00c3\u00a9":310,
    \\"\u00d8\u00a7":311,"\u00e0\u00a5":312,"\u00e2\u0133":313,"\u0120'":314,"\u0120I":315,"\u0120n":316,"\u0120x":317,
    \\"\u0120\u00c3":318,"\u0120\u00f0\u0141":319,"\u0120sp":320,"\u013b\u0124":321,"\u00f0\u0141\u013b\u0124":322,"end":323,
    \\"\u0120spac":324,"de":325,"he":326,"re":327,"\u00a4\u00a9":328,"\u00e5\u00a4\u00a9":329,"\u0120m":330,"\u00e3\u0122\u0124":331,
    \\"The":332,"pr":333,"sw":334,"ta":335,"\u00a5\u00bd":336,"\u00e3\u0124":337,"\u00e5\u00a5\u00bd":338,"\u00ef\u00bc":339,
    \\"text":340,"\u0120answ":341,"\u0120the":342,"\u0120answer":343,"!!":344,"\":":345,"<think":346,">\u010a\u010a":347,
    \\"??":348,"He":349,"SE":350,"_st":351,"_ca":352,"az":353,"ed":354,"funct":355,"hi":356,"it":357,"ix":358,"ith":359,
    \\"ilin":360,"ion":361,"mp":362,"og":363,"ow":364,"ox":365,"too":366,"ve":367,"\u00a8\u00e0\u00a4":368,"\u00a8\u00d8\u00a7":369,
    \\"\u00aa\u00e0\u00b8":370,"\u00b2\u00d1":371,"\u00c3\u00af":372,"\u00d0\u00b2\u00d1":373,"\u00d1\u0122":374,"\u00d8\u00a8\u00d8\u00a7":375,
    \\"\u00d9\u0126":376,"\u00d9\u0127":377,"\u00e2\u0122":378,"\u00e3\u0125":379,"\u00eb\u012d":380,"\u0109c":381,"\u0120\"":382,
    \\"\u0120*":383,"\u0120b":384,"\u0120f":385,"\u0120o":386,"\u012f\u00f0\u0141":387,"ing":388,"\u0120\u0120\u010a":389,
    \\"\u00e0\u00b8\u00aa\u00e0\u00b8":390,"\u010a\u010a\u010a":391,"\u00e0\u00a4\u00a8\u00e0\u00a4":392,"tem":393,"art":394,
    \\"\u0120item":395,"```":396,"railin":397,"\u0120ne":398,"\u00f0\u0141\u013b\u0124\u00f0\u0141\u013b\u0124":399,"\u0120spaces":400,
    \\"tab":401,"Hello":402,"_start":403,"_call":404,"function":405,"ixed":406,"tool":407,"\u00e2\u0122\u012f\u00f0\u0141":408,
    \\"railing":409,"\u00e2\u0122\u012f\u00f0\u0141\u0133":410,"):":411,"\u00e4\u00bb":412,"):\u010a":413,"')":414,"('":415,
    \\";\u010a":416,"ad":417,"al":418,"ain":419,"ge":420,"rn":421,"tu":422,"val":423,"\u00b0\u0136":424,"\u00b8\u0138":425,
    \\"\u00be\u012a":426,"\u00e4\u00b8\u0138":427,"\u00e5\u00be\u012a":428,"\u00e6\u00b0\u0136":429,"\u00e7\u0137":430,
    \\"\u0120+":431,"\u0120re":432,"\u0120text":433,"\u012c\u00e5\u00a4\u00a9":434,"int":435,"\u0120and":436,"def":437,
    \\"\u00e5\u00a4\u00a9\u00e6\u00b0\u0136":438,"\u0120main":439,"print":440,"\u00ef\u00bc\u012e":441,"\u00e4\u00bb\u012c\u00e5\u00a4\u00a9":442,
    \\"')\u010a":443,"turn":444,"valu":445,"\u00e4\u00b8\u0138\u00e7\u0137":446,"\u00e5\u00be\u012a\u00e5\u00a5\u00bd":447,
    \\"\u00e5\u00a4\u00a9\u00e6\u00b0\u0136\u00e5\u00be\u012a\u00e5\u00a5\u00bd":448,"\u00e4\u00bb\u012c\u00e5\u00a4\u00a9\u00e5\u00a4\u00a9\u00e6\u00b0\u0136\u00e5\u00be\u012a\u00e5\u00a5\u00bd":449,
    \\"\u00e4\u00b8\u0138\u00e7\u0137\u012e":450,"\"}":451,"#f":452,"&y":453,"'S":454,"'b":455,"'d":456,"'m":457,"'s":458,
    \\"'t":459,"'ll":460,"'ve":461,"()":462,"(b":463,"(x":464,")[":465,",\u010a":466,"-p":467,".)":468,".b":469,".c":470,
    \\"//":471,"/a":472,"/b":473,"/an":474,"://":475,";\u010a\u010a\u010a":476,"<function":477,"<tool":478,"=f":479,">re":480,
    \\"?!":481,"?x":482,"?\u010a":483,"ASE":484,"CT":485,"CASE":486,"ER":487,"ECT":488,"FF":489,"FR":490,"HER":491,"LECT":492,
    \\"Mixed":493,"OM":494,"Re":495,"Tit":496,"WHER":497,"\\s":498,"],":499,"]{":500,"_w":501,"_end":502,"ap":503,"ate":504,
    \\"amp":505,"a\u00c3\u00af":506,"bsp":507,"ck":508,"c\u00c3":509,"cor":510,"d\u00c3\u00a9":511,"dow":512,"em":513,
    \\"ep":514,"ex":515,"ey":516,"fn":517,"foo":518,"f\u00c3\u00a9":519,"ftext":520,"ht":521,"hes":522,"h\u00c3\u00a9":523,
    \\"id":524,"ip":525,"ist":526,"ide":527,"ick":528,"ji":529,"ju":530,"key":531,"ld":532,"las":533,"laz":534,"mor":535,
    \\"n\u00c3\u00af":536,"nbsp":537,"om":538,"oftext":539,"oid":540,"oji":541,"ps":542,"py":543,"phi":544,"pip":545,
    \\"row":546,"ser":547,"squ":548,"sep":549,"sist":550,"trailing":551,"tps":552,"ux":553,"user":554,"ver":555,"void":556,
    \\"wo":557,"win":558,"wline":559,"wor":560,"xFF":561,"{\"":562,"{\u010a":563,"|>\u010a":564,"|pip":565,"}<":566,"}\u010a":567,
    \\"\u00a4\u00ed":568,"\u00a4\u00e0\u00a5":569,"\u00a5\u00e6":570,"\u00a5\u00e0\u00b8":571,"\u00a6\u00e0\u00a5":572,
    \\"\u00a7\u00e0":573,"\u00a7\u00e0\u00b8":574,"\u00a7\u00e3\u0123":575,"\u00a8\u00e2\u0122\u012f\u00f0\u0141\u0133":576,
    \\"\u00a9\u00e2\u0122\u012f\u00f0\u0141\u0133":577,"\u00aa\u0140":578,"\u00ac\u00e8":579,"\u00ae\u00e0\u00a4":580,
    \\"\u00ae\u00e3\u0125":581,"\u00af\u00e0\u00a4":582,"\u00b0\u00d0\u00b2\u00d1":583,"\u00b1\u00d8":584,"\u00b1\u00e0\u00b8\u00aa\u00e0\u00b8":585,
    \\"\u00b2\u00e0\u00b8":586,"\u00b4\u00d1\u0122":587,"\u00b5\u0143":588,"\u00b5\u00e0\u00b8":589,"\u00b6d\u00c3\u00a9":590,
    \\"\u00b8\u00ec":591,"\u00b8\u00e0\u00a5":592,"\u00b8\u00d1\u0122":593,"\u00b9\u0124":594,"\u00b9\u00d8\u00a7":595,
    \\"\u00b9\u00e3\u0125":596,"\u00bc\u00d0":597,"\u00bd\u0142":598,"\u00bf\u00e0\u00a4":599},"merges":["i n","\u0120 \u0120",
    \\"\u00e0 \u00b8","t h","\u010a \u010a","\u00e0 \u00a4","\u00f0 \u0141","l in","o n","a n","l l","t e","a r","e s",
    \\"\u0120 =","lin e","\u0120 i","\u0120\u0120 \u0120","e r","o r","\u00e3 \u0123","< /","< |","> \u010a","` `","e n",
    \\"q u","r a","s p","s t","\u00e3 \u0122","\u010d \u010a","\u0120 d","\u0120 an","in k","th ink","x t","\u0120 t",
    \\"\u0120 w","\u0120 th","ll o","+ +","- -","= =","a c","a s","c a","c t","i m","l e","n ct","o o","u nct","| >",
    \\"\u00c3 \u00a9","\u00d8 \u00a7","\u00e0 \u00a5","\u00e2 \u0133","\u0120 '","\u0120 I","\u0120 n","\u0120 x","\u0120 \u00c3",
    \\"\u0120 \u00f0\u0141","\u0120 sp","\u013b \u0124","\u00f0\u0141 \u013b\u0124","en d","\u0120sp ac","d e","h e",
    \\"r e","\u00a4 \u00a9","\u00e5 \u00a4\u00a9","\u0120 m","\u00e3\u0122 \u0124","T he","p r","s w","t a","\u00a5 \u00bd",
    \\"\u00e3 \u0124","\u00e5 \u00a5\u00bd","\u00ef \u00bc","te xt","\u0120an sw","\u0120th e","\u0120answ er","! !",
    \\"\" :","< think","> \u010a\u010a","? ?","H e","S E","_ st","_ ca","a z","e d","f unct","h i","i t","i x","i th",
    \\"i lin","i on","m p","o g","o w","o x","t oo","v e","\u00a8 \u00e0\u00a4","\u00a8 \u00d8\u00a7","\u00aa \u00e0\u00b8",
    \\"\u00b2 \u00d1","\u00c3 \u00af","\u00d0 \u00b2\u00d1","\u00d1 \u0122","\u00d8 \u00a8\u00d8\u00a7","\u00d9 \u0126",
    \\"\u00d9 \u0127","\u00e2 \u0122","\u00e3 \u0125","\u00eb \u012d","\u0109 c","\u0120 \"","\u0120 *","\u0120 b","\u0120 f",
    \\"\u0120 o","\u012f \u00f0\u0141","in g","\u0120\u0120 \u010a","\u00e0\u00b8 \u00aa\u00e0\u00b8","\u010a\u010a \u010a",
    \\"\u00e0\u00a4 \u00a8\u00e0\u00a4","te m","ar t","\u0120i tem","`` `","ra ilin","\u0120n e","\u00f0\u0141\u013b\u0124 \u00f0\u0141\u013b\u0124",
    \\"\u0120spac es","ta b","He llo","_st art","_ca ll","funct ion","ix ed","too l","\u00e2\u0122 \u012f\u00f0\u0141",
    \\"railin g","\u00e2\u0122\u012f\u00f0\u0141 \u0133",") :","\u00e4 \u00bb","): \u010a","' )","( '","; \u010a","a d",
    \\"a l","a in","g e","r n","t u","v al","\u00b0 \u0136","\u00b8 \u0138","\u00be \u012a","\u00e4 \u00b8\u0138","\u00e5 \u00be\u012a",
    \\"\u00e6 \u00b0\u0136","\u00e7 \u0137","\u0120 +","\u0120 re","\u0120 text","\u012c \u00e5\u00a4\u00a9","in t","\u0120an d",
    \\"de f","\u00e5\u00a4\u00a9 \u00e6\u00b0\u0136","\u0120m ain","pr int","\u00ef\u00bc \u012e","\u00e4\u00bb \u012c\u00e5\u00a4\u00a9",
    \\"') \u010a","tu rn","val u","\u00e4\u00b8\u0138 \u00e7\u0137","\u00e5\u00be\u012a \u00e5\u00a5\u00bd","\u00e5\u00a4\u00a9\u00e6\u00b0\u0136 \u00e5\u00be\u012a\u00e5\u00a5\u00bd",
    \\"\u00e4\u00bb\u012c\u00e5\u00a4\u00a9 \u00e5\u00a4\u00a9\u00e6\u00b0\u0136\u00e5\u00be\u012a\u00e5\u00a5\u00bd",
    \\"\u00e4\u00b8\u0138\u00e7\u0137 \u012e","\" }","# f","& y","' S","' b","' d","' m","' s","' t","' ll","' ve","( )",
    \\"( b","( x",") [",", \u010a","- p",". )",". b",". c","/ /","/ a","/ b","/ an",": //","; \u010a\u010a\u010a","< function",
    \\"< tool","= f","> re","? !","? x","? \u010a","A SE","C T","C ASE","E R","E CT","F F","F R","H ER","L ECT","M ixed",
    \\"O M","R e","T it","W HER","\\ s","] ,","] {","_ w","_ end","a p","a te","a mp","a \u00c3\u00af","b sp","c k","c \u00c3",
    \\"c or","d \u00c3\u00a9","d ow","e m","e p","e x","e y","f n","f oo","f \u00c3\u00a9","f text","h t","h es","h \u00c3\u00a9",
    \\"i d","i p","i st","i de","i ck","j i","j u","k ey","l d","l as","l az","m or","n \u00c3\u00af","n bsp","o m","o ftext",
    \\"o id","o ji","p s","p y","p hi","p ip","r ow","s er","s qu","s ep","s ist","t railing","t ps","u x","u ser","v er",
    \\"v oid","w o","w in","w line","w or","x FF","{ \"","{ \u010a","| >\u010a","| pip","} <","} \u010a","\u00a4 \u00ed",
    \\"\u00a4 \u00e0\u00a5","\u00a5 \u00e6","\u00a5 \u00e0\u00b8","\u00a6 \u00e0\u00a5","\u00a7 \u00e0","\u00a7 \u00e0\u00b8",
    \\"\u00a7 \u00e3\u0123","\u00a8 \u00e2\u0122\u012f\u00f0\u0141\u0133","\u00a9 \u00e2\u0122\u012f\u00f0\u0141\u0133",
    \\"\u00aa \u0140","\u00ac \u00e8","\u00ae \u00e0\u00a4","\u00ae \u00e3\u0125","\u00af \u00e0\u00a4","\u00b0 \u00d0\u00b2\u00d1",
    \\"\u00b1 \u00d8","\u00b1 \u00e0\u00b8\u00aa\u00e0\u00b8","\u00b2 \u00e0\u00b8","\u00b4 \u00d1\u0122","\u00b5 \u0143",
    \\"\u00b5 \u00e0\u00b8","\u00b6 d\u00c3\u00a9","\u00b8 \u00ec","\u00b8 \u00e0\u00a5","\u00b8 \u00d1\u0122","\u00b9 \u0124",
    \\"\u00b9 \u00d8\u00a7","\u00b9 \u00e3\u0125","\u00bc \u00d0","\u00bd \u0142","\u00bf \u00e0\u00a4"]}}
;

const cases = [_]Case{
    .{ .text = "Hello, world!", .ids = &.{ 402, 11, 294, 275, 532, 0 }, .pieces = &.{ 5, 1, 6, 1 } },
    .{ .text = "The quick brown fox jumps over the lazy dog.", .ids = &.{ 332, 220, 282, 528, 384, 546, 77, 385, 365, 220, 530, 362, 82, 386, 555, 342, 220, 534, 88, 288, 363, 13 }, .pieces = &.{ 3, 6, 6, 4, 6, 5, 4, 5, 4, 1 } },
    .{ .text = "it's IT'S don't we've they'll I'd I'm 'Re", .ids = &.{ 357, 458, 315, 51, 454, 288, 264, 459, 294, 68, 461, 342, 88, 460, 315, 456, 315, 457, 314, 495 }, .pieces = &.{ 2, 2, 3, 2, 4, 2, 3, 3, 5, 3, 2, 2, 2, 2, 2, 2 } },
    .{ .text = "1234567 42 007 3.14159", .ids = &.{ 16, 17, 18, 19, 20, 21, 22, 220, 19, 17, 220, 15, 15, 22, 220, 18, 13, 16, 19, 16, 20, 24 }, .pieces = &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 } },
    .{ .text = "a\n\nb\tc  d", .ids = &.{ 64, 260, 65, 381, 220, 288 }, .pieces = &.{ 1, 2, 1, 2, 1, 2 } },
    .{ .text = "def f(x):\n    return x ** 2  # square\n", .ids = &.{ 437, 385, 464, 413, 273, 432, 444, 317, 383, 9, 220, 17, 220, 220, 2, 220, 548, 268, 68, 198 }, .pieces = &.{ 3, 2, 2, 3, 3, 7, 2, 3, 1, 1, 1, 2, 7, 1 } },
    .{ .text = "fn main() void {\n\tconst x: u32 = 0xFF;\n}\n", .ids = &.{ 517, 439, 462, 220, 556, 220, 563, 381, 264, 285, 317, 25, 220, 84, 18, 17, 270, 220, 15, 561, 416, 567 }, .pieces = &.{ 2, 5, 2, 5, 3, 6, 2, 1, 2, 1, 1, 2, 1, 1, 3, 2, 2 } },
    .{ .text = "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{3067}\u{3059}\u{3002}", .ids = &.{ 162, 245, 570, 250, 579, 578, 276, 581, 228, 337, 255, 337, 596, 230, 276, 575, 247, 331 }, .pieces = &.{ 30, 3 } },
    .{ .text = "\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}\u{ff01}\u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{3002}", .ids = &.{ 160, 598, 338, 441, 450, 339, 223, 449, 331 }, .pieces = &.{ 6, 9, 21, 3 } },
    .{ .text = "\u{d55c}\u{ad6d}\u{c5b4} \u{d14d}\u{c2a4}\u{d2b8}\u{c785}\u{b2c8}\u{b2e4}", .ids = &.{ 169, 243, 250, 166, 588, 168, 244, 112, 220, 169, 227, 235, 168, 232, 568, 232, 591, 252, 227, 380, 230, 380, 97 }, .pieces = &.{ 9, 19 } },
    .{ .text = "\u{417}\u{434}\u{440}\u{430}\u{432}\u{441}\u{442}\u{432}\u{443}\u{439}, \u{43c}\u{438}\u{440}!", .ids = &.{ 140, 245, 140, 587, 140, 583, 223, 141, 224, 373, 225, 140, 117, 11, 220, 140, 597, 593, 0 }, .pieces = &.{ 20, 1, 7, 1 } },
    .{ .text = "emoji: \u{1f600} \u{1f680} mixed \u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467} text", .ids = &.{ 513, 541, 25, 319, 246, 222, 319, 248, 222, 330, 406, 319, 239, 576, 577, 100, 433 }, .pieces = &.{ 5, 1, 5, 5, 6, 19, 5 } },
    .{ .text = "   leading and trailing   ", .ids = &.{ 257, 220, 305, 417, 388, 436, 293, 409, 273 }, .pieces = &.{ 2, 8, 4, 9, 3 } },
    .{ .text = "MixedCASE_with-punct/and\\slashes|pipes", .ids = &.{ 493, 486, 501, 359, 467, 308, 474, 67, 498, 533, 522, 565, 269 }, .pieces = &.{ 9, 5, 6, 4, 8, 6 } },
    .{ .text = "h\u{e9}llo na\u{ef}ve caf\u{e9}", .ids = &.{ 523, 296, 316, 506, 367, 220, 302, 519 }, .pieces = &.{ 6, 7, 6 } },
    .{ .text = "tab\tseparated\tvalues\r\nwindows line\r\n", .ids = &.{ 401, 197, 549, 268, 504, 67, 197, 445, 269, 287, 558, 512, 82, 220, 271, 287 }, .pieces = &.{ 3, 10, 7, 2, 7, 5, 2 } },
    .{ .text = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .ids = &.{ 601, 554, 198, 402, 602, 198, 601, 301, 550, 265, 83, 198, 607, 260, 608, 260 }, .pieces = &.{ 2, 2, 6, 2, 4, 1, 5, 2, 2, 4, 3, 2, 2, 6, 2, 9, 1, 6, 3, 2, 5, 3 } },
    .{ .text = "x<|endoftext|>y", .ids = &.{ 87, 600, 88 }, .pieces = &.{ 1, 2, 9, 2, 1 } },
    .{ .text = "<think>reasoning</think> answer", .ids = &.{ 607, 327, 301, 264, 388, 608, 343 }, .pieces = &.{ 6, 10, 2, 5, 1, 7 } },
    .{ .text = "<tool_call>\n<function=f>\n</function>\n</tool_call>", .ids = &.{ 603, 198, 477, 479, 279, 277, 405, 279, 604 }, .pieces = &.{ 5, 5, 2, 9, 2, 2, 2, 8, 2, 2, 4, 5, 1 } },
    .{ .text = "", .ids = &.{}, .pieces = &.{} },
    .{ .text = " ", .ids = &.{220}, .pieces = &.{1} },
    .{ .text = "\n\n\n", .ids = &.{391}, .pieces = &.{3} },
    .{ .text = "  \n  \n", .ids = &.{ 389, 389 }, .pieces = &.{6} },
    .{ .text = "word   \n   next", .ids = &.{ 560, 67, 273, 198, 257, 398, 292 }, .pieces = &.{ 4, 4, 2, 5 } },
    .{ .text = "$100.00 + \u{20ac}5 = ok?!", .ids = &.{ 3, 16, 15, 15, 13, 15, 15, 431, 220, 158, 224, 105, 20, 270, 386, 74, 481 }, .pieces = &.{ 1, 1, 1, 1, 1, 1, 1, 2, 4, 1, 2, 3, 2 } },
    .{ .text = "https://example.com/a/b?x=1&y=2#frag", .ids = &.{ 521, 552, 475, 515, 505, 305, 470, 538, 472, 473, 482, 28, 16, 453, 28, 17, 452, 283, 70 }, .pieces = &.{ 5, 3, 7, 4, 2, 2, 2, 1, 1, 2, 1, 1, 5 } },
    .{ .text = "{\"key\": [1, 2, 3], \"s\": \"v\"}", .ids = &.{ 562, 531, 345, 220, 58, 16, 11, 220, 17, 11, 220, 18, 499, 382, 82, 345, 382, 85, 451 }, .pieces = &.{ 2, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 2, 2, 1, 2 } },
    .{ .text = "a'b 'c d' 'S", .ids = &.{ 64, 455, 314, 66, 288, 6, 314, 50 }, .pieces = &.{ 1, 2, 2, 1, 2, 1, 2, 1 } },
    .{ .text = "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}", .ids = &.{ 377, 148, 584, 255, 375, 220, 375, 376, 148, 595, 376, 377 }, .pieces = &.{ 10, 15 } },
    .{ .text = "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}", .ids = &.{ 392, 580, 592, 235, 261, 569, 229, 220, 261, 572, 223, 392, 599, 582, 122 }, .pieces = &.{ 18, 19 } },
    .{ .text = "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}\u{e0a}\u{e32}\u{e27}\u{e42}\u{e25}\u{e01}", .ids = &.{ 390, 574, 585, 242, 258, 589, 232, 258, 586, 573, 594, 258, 571, 223 }, .pieces = &.{36} },
    .{ .text = "\u{663}\u{664}\u{665} \u{2460}\u{2461}\u{2462} \u{bd}", .ids = &.{ 149, 96, 149, 97, 149, 98, 220, 313, 254, 313, 94, 313, 95, 220, 126, 121 }, .pieces = &.{ 2, 2, 2, 1, 3, 3, 3, 1, 2 } },
    .{ .text = "++++----==== !!! ???\n", .ids = &.{ 297, 297, 298, 298, 299, 299, 220, 344, 0, 220, 348, 483 }, .pieces = &.{ 12, 4, 5 } },
    .{ .text = "line1\nline2\r\n\r\nline3", .ids = &.{ 271, 16, 198, 271, 17, 287, 287, 271, 18 }, .pieces = &.{ 4, 1, 1, 4, 1, 4, 4, 1 } },
    .{ .text = "tabs\t\t\tmore", .ids = &.{ 401, 82, 197, 197, 197, 535, 68 }, .pieces = &.{ 4, 2, 5 } },
    .{ .text = "     5 spaces then x", .ids = &.{ 257, 257, 220, 20, 400, 295, 281, 317 }, .pieces = &.{ 4, 1, 1, 7, 5, 2 } },
    .{ .text = "ends with spaces   ", .ids = &.{ 323, 82, 294, 359, 400, 273 }, .pieces = &.{ 4, 5, 7, 3 } },
    .{ .text = "trailing newline\n", .ids = &.{ 551, 398, 559, 198 }, .pieces = &.{ 8, 8, 1 } },
    .{ .text = "foo.bar(baz)[qux]{quux}<corge>", .ids = &.{ 518, 469, 268, 463, 353, 465, 282, 87, 500, 282, 553, 566, 510, 420, 29 }, .pieces = &.{ 3, 4, 4, 2, 3, 2, 4, 2, 5, 1 } },
    .{ .text = "SELECT * FROM t WHERE id = 42;", .ids = &.{ 350, 492, 383, 220, 490, 494, 293, 220, 497, 36, 272, 67, 270, 220, 19, 17, 26 }, .pieces = &.{ 6, 2, 5, 2, 6, 3, 2, 1, 1, 1, 1 } },
    .{ .text = "\u{a0}nbsp\u{3000}ideographic space", .ids = &.{ 126, 254, 537, 286, 222, 527, 363, 283, 544, 66, 324, 68 }, .pieces = &.{ 6, 14, 6 } },
    .{ .text = "\u{dc}n\u{ef}c\u{f6}d\u{e9} \u{c0}\u{c9}\u{ce} \u{f1} \u{df}", .ids = &.{ 127, 250, 536, 509, 590, 318, 222, 127, 231, 127, 236, 318, 109, 318, 253 }, .pieces = &.{ 11, 7, 3, 3 } },
    .{ .text = "\u{1f642}\u{1f642}\u{1f642}", .ids = &.{ 399, 322 }, .pieces = &.{12} },
    .{ .text = "# Title\n\n* item one\n* item two\n\n```python\nprint('hi')\n```\n", .ids = &.{ 2, 220, 496, 305, 260, 9, 395, 220, 264, 68, 198, 9, 395, 293, 557, 260, 396, 543, 259, 264, 198, 440, 415, 356, 443, 396, 198 }, .pieces = &.{ 1, 6, 2, 1, 5, 4, 1, 1, 5, 4, 2, 3, 6, 1, 5, 2, 2, 3, 4 } },
    .{ .text = "a,\n b", .ids = &.{ 64, 466, 384 }, .pieces = &.{ 1, 2, 2 } },
    .{ .text = "x = y;\n\n\n\ty = z;", .ids = &.{ 87, 270, 220, 88, 476, 197, 88, 270, 220, 89, 26 }, .pieces = &.{ 1, 2, 2, 4, 2, 2, 2, 1 } },
    .{ .text = "The answer is 1,234,567.89 (approx.)", .ids = &.{ 332, 343, 272, 82, 220, 16, 11, 17, 18, 19, 11, 20, 21, 22, 13, 23, 24, 220, 7, 503, 333, 365, 468 }, .pieces = &.{ 3, 7, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 6, 2 } },
};

test "the pre-tokenizer cuts every sample text like Hugging Face" {
    const a = testing.allocator;
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(a);
    for (cases) |case| {
        ends.clearRetainingCapacity();
        try pretokenize.split(a, case.text, &ends);
        var at: usize = 0;
        try testing.expectEqual(case.pieces.len, ends.items.len);
        for (case.pieces, ends.items) |len, end| {
            at += len;
            testing.expectEqual(at, end) catch |err| {
                std.debug.print("text <{s}>\n", .{case.text});
                return err;
            };
        }
    }
}

test "the encoder gives the ids of Hugging Face and decodes them back" {
    const a = testing.allocator;
    var bpe = try HfBpe.init(a, mini_json);
    defer bpe.deinit();
    for (cases) |case| {
        const got = try bpe.encode(a, case.text);
        defer a.free(got);
        testing.expectEqualSlices(u32, case.ids, got) catch |err| {
            std.debug.print("text <{s}>\n", .{case.text});
            return err;
        };
        const back = try bpe.decode(a, got);
        defer a.free(back);
        try testing.expectEqualStrings(case.text, back);
    }
}

test "added tokens have their ids and a text of their own" {
    const a = testing.allocator;
    var bpe = try HfBpe.init(a, mini_json);
    defer bpe.deinit();
    try testing.expectEqual(@as(?u32, 600), bpe.addedId("<|endoftext|>"));
    try testing.expectEqual(@as(?u32, 602), bpe.addedId("<|im_end|>"));
    try testing.expectEqual(@as(?u32, null), bpe.addedId("<|nothing|>"));
    try testing.expectEqualStrings("<|im_start|>", try bpe.tokenBytes(601));
    try testing.expectError(error.InvalidId, bpe.tokenBytes(bpe.vocabSize()));
}

test "a pre-tokenizer pattern that is not the Qwen one is refused" {
    const a = testing.allocator;
    const mutated = try std.mem.replaceOwned(u8, a, mini_json, "|\\\\p{N}|", "|\\\\p{N}{1,3}|");
    defer a.free(mutated);
    try testing.expect(mutated.len > mini_json.len);
    try testing.expectError(error.UnsupportedPattern, HfBpe.init(a, mutated));
}

test "a merge that names an unknown token is malformed" {
    const a = testing.allocator;
    const mutated = try std.mem.replaceOwned(u8, a, mini_json, "\"merges\":[\"i n\"", "\"merges\":[\"i zzzz\"");
    defer a.free(mutated);
    try testing.expectError(error.Malformed, HfBpe.init(a, mutated));
}
