#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

EXPORT int mi_threads_used(int requested) {
    int actual=0;
    #pragma omp parallel num_threads(requested)
    {
        #pragma omp single
        actual=omp_get_num_threads();
    }
    return actual;
}

// metric: 0=I(Zj;Y), 1=I(Zj;Zselected), 2=I((Zj,Zselected);Y).
// Each OpenMP thread owns its count workspace. No atomic or shared counters.
EXPORT int mi_scores(const int32_t* p,const int32_t* y,const int32_t* ids,
                     int m,int n,int q,int c,int cy,int selected,int metric,
                     int threads,double* output) {
    if(m<1||n<1||q<0||c<1||cy<1||threads<1||selected<0||selected>=m||metric<0||metric>2)return -1;
    const int nx=metric==2?c*c:c, ny=metric==1?c:cy;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int64_t> count(static_cast<size_t>(nx)*ny),rows(nx),cols(ny);
        #pragma omp for schedule(static)
        for(int r=0;r<q;++r) {
            std::fill(count.begin(),count.end(),0);
            std::fill(rows.begin(),rows.end(),0);
            std::fill(cols.begin(),cols.end(),0);
            const int j=ids[r];
            for(int i=0;i<n;++i) {
                const int a=metric==2?p[j*n+i]*c+p[selected*n+i]:p[j*n+i];
                const int b=metric==1?p[selected*n+i]:y[i];
                ++count[a*ny+b];++rows[a];++cols[b];
            }
            double sum=0.;
            for(int a=0;a<nx;++a)for(int b=0;b<ny;++b){
                const auto v=count[a*ny+b];
                if(v)sum+=static_cast<double>(v)*std::log(static_cast<double>(v)*n/(static_cast<double>(rows[a])*cols[b]));
            }
            output[r]=std::max(0.,sum/n);
        }
    }
    return 0;
}
