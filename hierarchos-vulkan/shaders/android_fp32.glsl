// Shared with out_norm_inference and frontend_affine_inference.
// Positive normal inputs only (finite clamped rows, variance + epsilon).
// Vulkan permits approximate sqrt/div. Carry two binary digits at a time,
// round the square root, then independently round the reciprocal.
float roundedRoot(float x) {
    uint u = floatBitsToUint(x);
    int e = int(u >> 23) - 127;
    uint digits = ((u & 0x7fffffu) | 0x800000u) << uint(7 + (e & 1));
    uint r = 0u, q = 0u;
    for (int i=0; i<24; ++i) {
        r = (r << 2) | (digits >> 30);
        digits <<= 2;
        uint trial = 4u*q + 1u;
        q <<= 1;
        if (r >= trial) { r -= trial; ++q; }
    }
    q += uint(r > q);
    return uintBitsToFloat((uint((e >> 1) + 126) << 23) + q);
}

float roundedInverse(float x) {
    uint u = floatBitsToUint(x);
    uint d = (u & 0x7fffffu) | 0x800000u;
    uint r = 0x800000u, q = 0u;
    for (int i=0; i<24; ++i) {
        r <<= 1;
        q <<= 1;
        if (r >= d) { r -= d; ++q; }
    }
    q += uint(2u*r > d || (2u*r == d && (q & 1u) != 0u));
    return uintBitsToFloat(((252u - (u >> 23)) << 23) + q);
}

// hi, lo with a sticky low bit.
uvec2 shifted(uvec2 x, uint n) {
    if (n == 0u) return x;
    if (n >= 64u) return uvec2(0,1);
    if (n >= 32u) {
        x.y = x.x | uint(x.y != 0u);
        x.x = 0u;
        n -= 32u;
        if (n == 0u) return x;
    }
    return uvec2(x.x >> n, (x.x << (32u-n)) | (x.y >> n) | uint((x.y << (32u-n)) != 0u));
}

float madd(float a,float b,float c) {
    uint u=floatBitsToUint(a), v=floatBitsToUint(b), z=floatBitsToUint(c);
    uint eu=(u>>23)&255u, ev=(v>>23)&255u, ez=(z>>23)&255u;
    if (eu==0u || ev==0u || ez==0u || max(max(eu,ev),ez)==255u) return fma(a,b,c);
    uint signP=(u^v)&0x80000000u, signZ=z&0x80000000u;
    uvec2 p;
    umulExtended((u&0x7fffffu)|0x800000u, (v&0x7fffffu)|0x800000u, p.x, p.y);
    int high=int(p.x>>15);
    int ep=int(eu+ev)-127+high;
    uint l=uint(16-high);
    p=uvec2((p.x<<l)|(p.y>>(32u-l)),p.y<<l);
    uvec2 t=uvec2(((z&0x7fffffu)|0x800000u)<<7,0);
    int e=max(ep,int(ez));
    p=shifted(p,uint(e-ep));
    t=shifted(t,uint(e-int(ez)));
    if (p.x<t.x || (p.x==t.x && p.y<t.y)) {
        uvec2 tmp=p; p=t; t=tmp;
        uint st=signP; signP=signZ; signZ=st;
    }
    if (signP==signZ) {
        p=uvec2(p.x+t.x+uint(p.y+t.y<p.y),p.y+t.y);
        if (p.x>=0x80000000u) { p=shifted(p,1u); ++e; }
    } else {
        p=uvec2(p.x-t.x-uint(p.y<t.y),p.y-t.y);
        if ((p.x|p.y)==0u) return 0.0;
        if (p.x==0u) { p=uvec2(p.y,0); e-=32; }
        if (p.x>=0x80000000u) { p=shifted(p,1u); ++e; }
        uint shift=uint(30-findMSB(p.x));
        if (shift>0u) { p.x=(p.x<<shift)|(p.y>>(32u-shift)); p.y<<=shift; e-=int(shift); }
    }
    if (e<=0 || e>=255) return fma(a,b,c);
    uint sig=p.x>>7, rem=p.x&127u;
    sig+=uint(rem>64u || (rem==64u && ((sig&1u)|p.y)!=0u));
    return uintBitsToFloat(signP | ((uint(e-1)<<23)+sig));
}


float fold4(vec4 lanes) {
    precise float total=(lanes.x+lanes.y)+(lanes.z+lanes.w);
    return total;
}

// Rounded division for finite normal operands and results.
float ratio(float a, float b) {
    uint u=floatBitsToUint(a), v=floatBitsToUint(b);
    uint eu=(u>>23)&255u, ev=(v>>23)&255u;
    if (min(eu,ev)==0u || max(eu,ev)==255u) return a/b;
    uint r=(u&0x7fffffu)|0x800000u, d=(v&0x7fffffu)|0x800000u;
    int e=int(eu)-int(ev)+127;
    if (r<d) { r<<=1; --e; }
    if (e<=0 || e>=255) return a/b;
    uint q=0u;
    for (uint i=0u;i<24u;i++) {
        q<<=1;
        if (r>=d) {r-=d; ++q;}
        r<<=1;
    }
    q+=uint(r>d || (r==d && (q&1u)!=0u));
    return uintBitsToFloat(((u^v)&0x80000000u) | ((uint(e-1)<<23)+q));
}

/* expf and positive log1pf adapted from libm (FreeBSD msun).
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 */
float portableExp(float x) {
    uint u=floatBitsToUint(abs(x));
    if (u>=0x42aeac50u) return exp(x);
    if (u<=0x39000000u) return 1.0+x;
    precise float kf=0.0;
    if (u>0x3eb17218u) {
        precise float k=x*1.4426950216 + sign(x)*0.5;
        kf=u>0x3f851592u ? trunc(k) : sign(x);
    }
    precise float hi=x-kf*6.9314575195e-1;
    precise float lo=kf*1.4286067653e-6;
    precise float t=hi-lo, xx=t*t;
    precise float c=t-xx*(1.6666625440e-1+xx*(-2.7667332906e-3));
    precise float y=1.0+(ratio(t*c,2.0-c)-lo+hi);
    return y*uintBitsToFloat(uint(127+int(kf))<<23);
}

float log1pPositive(float x) {
    if (x<5.960464477539063e-8) return x;
    precise float f=x,c=0.0,dk=0.0;
    if (floatBitsToUint(x)>=0x3ed413d0u) {
        precise float u=1.0+x;
        uint i=floatBitsToUint(u)+(0x3f800000u-0x3f3504f3u);
        dk=float(int(i>>23)-127);
        if (dk<25.0) {
            precise float rem=dk>=2.0 ? 1.0-(u-x) : x-(u-1.0);
            c=ratio(rem,u);
        }
        f=uintBitsToFloat((i&0x007fffffu)+0x3f3504f3u)-1.0;
    }
    precise float s=ratio(f,2.0+f),z=s*s,w=z*z;
    precise float r=z*(0.66666662693+w*0.28498786688)+w*(0.40000972152+w*0.24279078841);
    precise float h=0.5*f*f;
    precise float ans=s*(h+r)+(dk*9.0580006145e-6+c)-h+f+dk*6.9313812256e-1;
    return ans;
}
