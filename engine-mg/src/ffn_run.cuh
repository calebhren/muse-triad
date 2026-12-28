    int sw_fold[9]={};
    int sw_kind[9][4]={};
    // Settings are separate from the draft model.
    int fopt[3][WMAX+1]={};
    template<int TT> void ff_dispatch(Card& K,Kind kd,const Mat& m,float* y,int ldy,int code){
        const auto& a=K.lx;
        if(!code){lr_go<TT>(K,m,a,y,ldy,lcfg[kd][TT],seg[kd]);return;}
        const int order=code<0;
#define FFCASE(C,R,B,M) case C:k_ff<TT,R,B,M><<<dim3(m.rows/(32*R*B),4),32*B,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,ldy,order);break;
        switch(order?-code:code){
            FFCASE(1,1,4,1) FFCASE(2,1,8,1) FFCASE(3,2,4,1) FFCASE(4,2,8,1)
            FFCASE(5,1,8,2) FFCASE(6,2,4,3) FFCASE(7,1,4,4)
#define COMPACT(C,R,B,U) case C:k_ff<TT,R,B,1,U><<<dim3(m.rows/(32*R*B),4),32*B,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,ldy,order);break;
            COMPACT(8,1,4,1) COMPACT(9,1,8,1) COMPACT(10,2,4,1) COMPACT(11,2,8,1)
            COMPACT(12,1,4,2) COMPACT(13,1,8,2) COMPACT(14,2,4,2) COMPACT(15,2,8,2)
#undef COMPACT
            default:throw std::runtime_error("unknown FFN configuration");
        }
#undef FFCASE
    }
    void ff_product(Card& K,Kind kd,const Mat& m,int T,float* y,int ldy){
        if(m.nb!=26 || m.rows!=ldy || ldy!=(kd==GU?2*N:N))throw std::runtime_error("invalid FFN dimensions");
        int opt=fopt[kd==GU?0:2][T];
#define FFT(TT) case TT:ff_dispatch<TT>(K,kd,m,y,ldy,opt);break;
        switch(T){ FFT(1) FFT(2) FFT(3) FFT(4) FFT(5) FFT(6) FFT(7) FFT(8) }
#undef FFT
    }
    void ff_act(Card& K,int T){
        if(T<=4 && (sw_reduce[T]&2) && fopt[1][T])
            k_swprep<1,26,4,832><<<T,832,0,K.st>>>(K.gu,2*N,26,K.lx,size_t(T)*2*N);
        else if(fopt[1][T])k_lrprep<1,26,4><<<T,1024,0,K.st>>>(K.gu,2*N,26,K.lx,size_t(T)*2*N);
        else k_lrprep<1,NBD,SG_GU><<<T,1024,0,K.st>>>(K.gu,2*N,26,K.lx,size_t(T)*2*N);
    }

    int wide[WMAX+1]={};
    template<int TT> void wide_call(Card& K,Kind kd,const Mat& m,float* y,int p){
        auto &a=K.lx;
        int order=(p<0 && (kd==GU||kd==WD))?1:0;
        if(m.rows%256 || cdiv(m.nb,seg[kd])>7)throw std::runtime_error("bad wide shape");
#define WF(C,R,B,U) case C:k_wideff<TT,R,B,1,U><<<dim3(cdiv(m.rows,32*R*B),seg[kd]),32*B,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order,m.nb,seg[kd]);break;
        switch(p<0?-p:p){
            WF(1,1,8,1) WF(2,1,8,2) WF(3,1,8,4)
            WF(4,2,4,1) WF(5,2,4,2) WF(6,2,4,4)
            WF(7,2,8,1) WF(8,2,8,2) WF(9,2,8,4)

            WF(10,1,4,1) WF(11,1,4,2) WF(12,1,4,4)
#undef WF
#define WK(C,R,B,M,U) case C:k_banked<TT,R,B,M,U><<<dim3(cdiv(m.rows,32*R*B),seg[kd]),32*B,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order,m.nb,seg[kd]);break;
            WK(13,1,4,1,4) WK(14,1,8,1,4) WK(15,2,4,1,4) WK(16,2,8,1,4)
            WK(17,2,8,2,1) WK(18,2,8,2,2) WK(19,2,8,2,4) WK(20,1,8,2,1)
#undef WK
            default:throw std::runtime_error("bad wide tile");
        }
    }
    void shared_product(Card& K,Kind kd,const Mat& m,int T,float* y,int p){
        switch(T){
#define APPLY(TT) case TT:wide_call<TT>(K,kd,m,y,p);break;
            APPLY(1) APPLY(2) APPLY(3) APPLY(4) APPLY(5) APPLY(6) APPLY(7) APPLY(8)
#undef APPLY
            default:throw std::runtime_error("invalid shared width");
        }
    }

    int tile[9][4]={};
    // Wide launch sizing for the 12/12/8 configuration. In a layer with two
    // KV heads on a 12-head rank, attention has 112 groups instead of 104.
    // Keep the prior layout on global layers. Cache and split order are unchanged.
    const bool local_tiles=env("MG_TILE_LOCAL") && atoi(env("MG_TILE_LOCAL"));
    static bool valid_tile(int p){
        if(!p)return true;
        if(p<0||p>=900)return false;
        int b=p%100,v=p/100;
        return v>=1&&v<=8 && b>=3 && b<=(v<=4?16:10);
    }
    template<int TT> void strip(Card& K,Kind kd,const Mat& m,float* y,int p){
        auto& a=K.lx;
        const int order=(kd==GU||kd==WD)?1:0, b=p%100;
        if(m.rows%64 || m.nb>26 || cdiv(m.nb,seg[kd])>7 || (seg[kd]!=4 && seg[kd]!=6))
            throw std::runtime_error("wide dimensions");
#define STRIP(V,R,MX,U,P) case V:k_strip<TT,R,MX,U,P><<<dim3(cdiv(m.rows,32*R*b),seg[kd]),32*b,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order,m.nb,seg[kd]);break;
        switch(p/100){
            STRIP(1,1,16,1,false) STRIP(2,1,16,4,false)
            STRIP(3,1,16,2,true) STRIP(4,1,16,4,true)
            STRIP(5,2,10,1,false) STRIP(6,2,10,4,false)
            STRIP(7,2,10,2,true) STRIP(8,2,10,4,true)
            default: throw std::runtime_error("wide variant");
        }
#undef STRIP
    }
    // One shared instruction stream for all four products, independent CTA sizes.
    template<int T> void fold(Card& K,Kind kd,const Mat& m,float* y,int p){
        const auto& a=K.lx;
        if constexpr(T>=1 && T<=4){
            if((kd==GU || kd==WD) && flow_ffn && m.nb==26 && seg[kd]==4 && m.rows==(kd==GU?2*N:N)){
                // Decimal pairs allow independent GU and WD choices. Single digit selects both.
                const int mode=flow_ffn<10?flow_ffn:(kd==GU?flow_ffn/10:flow_ffn%10);
                if(mode>0 && mode<=9){
                    const int order=(mode==1||mode==4||mode==7)?0:(mode==9?2:1);
                    const int warps=(mode==3||mode==6)?8:order==0?15:16;
                    const dim3 grid=order?dim3((m.rows==2*N?112:56)*(warps==8?2:1)):dim3(cdiv(m.rows,32*warps),4);
#define FLOW_IL(P) k_fold_flow<T,P><<<grid,32*warps,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order)
                    if(mode<=3){FLOW_IL(3);}
                    else if(mode<=6){FLOW_IL(5);}
                    else {FLOW_IL(9);}
#undef FLOW_IL
                    return;
                }
            }
        }

        const int opt=sw_kind[T][int(kd)];
        if(opt>=30000)p=opt;
        const int v=p/1000,s=(p/100)%10,shape=p%100;
        if(v<30||v>39||s>6||shape>6||m.rows%64||m.nb>26||cdiv(m.nb,seg[kd])>7||(seg[kd]!=4&&seg[kd]!=6))
            throw std::runtime_error("invalid fold geometry");
        const bool single=(v==33||v==34||v==35||v==39);
        int b=kd==QKV?(m.rows==3328?6:m.rows==3584?7:5):8;
        if(single)b=kd==QKV?(m.rows==3328?13:m.rows==3584?14:10):kd==WO?8:15;
        if(shape==1)b=single?16:8;
        if(shape==2 && kd==WO)b=single?5:4;
        if(shape==3 && kd==QKV)b=single?8:4;
        if(shape==4 && kd==GU)b=single?16:7;
        if(shape==5 && kd==WO)b=single?12:6;
        if(shape==6 && kd==QKV)b=single?15:8;
        int order=kd==GU||kd==WD;
        if((kd==GU&&(s==1||s==3||s==4||s==6))||(kd==WD&&(s==2||s==3||s==5||s==6))){
            if((kd==GU?m.rows!=2*N:m.rows!=N)||m.nb!=26||v>=36)throw std::runtime_error("bad fold split");
            order=s>3?3:2;
            b=8;
        }
        if constexpr(T>=1 && T<=4){
            const int variant=opt ? (opt<30000 ? opt : 0) : sw_fold[T];
            if(variant){
                if(!single || b<4 || b>16 || (seg[kd]==6 && m.nb!=26) ||
                   (m.nb!=26 && m.nb!=6 && m.nb!=4))throw std::runtime_error("invalid short projection shape");
                const dim3 grid=order>=2?dim3(56*(m.rows/(32*104))):dim3(cdiv(m.rows,32*b),seg[kd]);
#define SWF(I) case I: k_fold_short<T,I><<<grid,32*b,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order,m.nb,seg[kd]);return;
                switch(variant){SWF(1) SWF(2) SWF(3) SWF(4) default:throw std::runtime_error("invalid short projection mode");}
#undef SWF
            }
        }
#define FOLD(C,R,MX,U,P,F) case C:{dim3 grid=order>=2?dim3(56*(m.rows/(32*104*R))):dim3(cdiv(m.rows,32*R*b),seg[kd]);F<T,R,MX,U,P><<<grid,32*b,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order,m.nb,seg[kd]);return;}
        switch(v){
            FOLD(30,2,8,4,1,k_fold) FOLD(31,2,8,4,2,k_fold) FOLD(32,2,8,4,0,k_fold)
            FOLD(33,1,16,4,2,k_fold) FOLD(34,1,16,4,0,k_fold) FOLD(35,1,16,2,2,k_fold)
            FOLD(36,2,8,4,true,k_flex8) FOLD(37,2,8,4,false,k_flex8) FOLD(38,2,8,2,true,k_flex8)
            FOLD(39,1,16,4,true,k_flex8)
        }
#undef FOLD
    }
    void project_w(Card& K,Kind kd,const Mat& m,int T,float* y,bool swa){
        if(guopt[T]>=30000){
#define USE_FOLD(T) case T:fold<T>(K,kd,m,y,guopt[T]);return;
            switch(T){USE_FOLD(1) USE_FOLD(2) USE_FOLD(3) USE_FOLD(4) USE_FOLD(5) USE_FOLD(6) USE_FOLD(7) USE_FOLD(8)}
#undef USE_FOLD
        }
        if(T==8 && cfg8.impl){flex8(K,kd,m,y);return;}
        const int p=local_tiles && T>=7 && !swa ? 0 : tile[T][kd];
        if(p){
            switch(T){
                case 5:strip<5>(K,kd,m,y,p);return;
                case 6:strip<6>(K,kd,m,y,p);return;
                case 7:strip<7>(K,kd,m,y,p);return;
                case 8:strip<8>(K,kd,m,y,p);return;
                default:throw std::runtime_error("invalid strip width");
            }
        }
        if(wide[T])shared_product(K,kd,m,T,y,wide[T]);
        else if(kd==GU || kd==WD)ff_product(K,kd,m,T,y,m.rows);
        else lr_T(K,kd,m,K.lx,T,y,m.rows);
    }
