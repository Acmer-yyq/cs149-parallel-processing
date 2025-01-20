#ifndef  __IMAGE_H__
#define  __IMAGE_H__

//一张图片由width*heght个像素点组成，每个像素记录的数据为4个值：RGBA（颜色模型中的红色、绿色、蓝色和透明度值）
struct Image {

    Image(int w, int h) {
        width = w;
        height = h;
        data = new float[4 * width * height];
    }

    void clear(float r, float g, float b, float a) {

        int numPixels = width * height;
        float* ptr = data;
        for (int i=0; i<numPixels; i++) {
            ptr[0] = r;
            ptr[1] = g;
            ptr[2] = b;
            ptr[3] = a;
            ptr += 4;
        }
    }

    int width;
    int height;
    float* data;
};


#endif
