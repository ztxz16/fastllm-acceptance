for(int i=0;i<hidden;i++){
            const float actual=out[r*hidden+i], expected=dot(ref.data(),m+down,i,hidden,inter);
            if(actual==expected) continue;
            // Reproduce the 16-lane SIMT reduction on CPU and independently
            // accumulate the mathematical dot in double precision.
            double exact=0;
            float lanes[16]{}, pair=0;
            const auto *weights=m+down;
            const double lut[]={0,.5,1,1.5,2,3,4,6};
            for(int j=0;j<inter;j++){
                int p=i*inter+j, b=(weights[p/2]>>(j%2*4))&15;
                double v=double(float(ref[j]))*std::ldexp(b&8?-lut[b&7]:lut[b&7],int(weights[hidden*inter/2+p/32])-127);
                exact+=v;
                if(j%2) lanes[(j/2)%16]+=pair+float(v);
                else pair=float(v);
            }
            for(int offset=8;offset>0;offset>>=1)
                for(int lane=0;lane<offset;++lane) lanes[lane]+=lanes[lane+offset];
            const double mid=(double(actual)+expected)*.5;
            const auto bits=[](float v){uint16_t b;BF x(v);std::memcpy(&b,&x,2);return int(b);};
            const float cpu=QA_TARGET_SM<80 ? float(BF(lanes[0])) : float(BF(float(exact)));
            if(!(std::isfinite(actual) && float(BF(actual))==actual && std::abs(bits(actual)-bits(expected))==1
                 && cpu==actual && (QA_TARGET_SM<80 || exact==mid))){
                fprintf(stderr,"rows=%d route=%d col=%d output=%g expected=%g exact=%.12g cpu=%g\n",
                        rows,r,i,actual,expected,exact,cpu);
                throw std::runtime_error("down projection mismatch");
            }
            std::printf("QA_ROUND mxfp4-%d %.12g %.12g %.12g\n",rows,actual,expected,exact);
        }
