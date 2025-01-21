#include <stdio.h>
#include <algorithm>
#include <getopt.h>
#include <math.h>
#include "CS149intrin.h"
#include "logger.h"
using namespace std;

#define EXP_MAX 10

Logger CS149Logger;

void usage(const char* progname);
void initValue(float* values, int* exponents, float* output, float* gold, unsigned int N);
void absSerial(float* values, float* output, int N);
void absVector(float* values, float* output, int N);
void clampedExpSerial(float* values, int* exponents, float* output, int N);
void clampedExpVector(float* values, int* exponents, float* output, int N);
float arraySumSerial(float* values, int N);
float arraySumVector(float* values, int N);
bool verifyResult(float* values, int* exponents, float* output, float* gold, int N);

int main(int argc, char * argv[]) {
  int N = 16;
  bool printLog = false;

  // parse commandline options ////////////////////////////////////////////
  int opt;
  static struct option long_options[] = {
    {"size", 1, 0, 's'},
    {"log", 0, 0, 'l'},
    {"help", 0, 0, '?'},
    {0 ,0, 0, 0}
  };

  while ((opt = getopt_long(argc, argv, "s:l?", long_options, NULL)) != EOF) {

    switch (opt) {
      case 's':
        N = atoi(optarg);
        if (N <= 0) {
          printf("Error: Workload size is set to %d (<0).\n", N);
          return -1;
        }
        break;
      case 'l':
        printLog = true;
        break;
      case '?':
      default:
        usage(argv[0]);
        return 1;
    }
  }


  float* values = new float[N+VECTOR_WIDTH];
  int* exponents = new int[N+VECTOR_WIDTH];
  float* output = new float[N+VECTOR_WIDTH];
  float* gold = new float[N+VECTOR_WIDTH];
  initValue(values, exponents, output, gold, N);

  clampedExpSerial(values, exponents, gold, N);
  clampedExpVector(values, exponents, output, N);

  //absSerial(values, gold, N);
  //absVector(values, output, N);

  printf("\e[1;31mCLAMPED EXPONENT\e[0m (required) \n");
  bool clampedCorrect = verifyResult(values, exponents, output, gold, N);
  if (printLog) CS149Logger.printLog();
  CS149Logger.printStats();

  printf("************************ Result Verification *************************\n");
  if (!clampedCorrect) {
    printf("@@@ Failed!!!\n");
  } else {
    printf("Passed!!!\n");
  }

  printf("\n\e[1;31mARRAY SUM\e[0m (bonus) \n");
  if (N % VECTOR_WIDTH == 0) {
    float sumGold = arraySumSerial(values, N);
    float sumOutput = arraySumVector(values, N);
    float epsilon = 0.1;
    bool sumCorrect = abs(sumGold - sumOutput) < epsilon * 2;
    if (!sumCorrect) {
      printf("Expected %f, got %f\n.", sumGold, sumOutput);
      printf("@@@ Failed!!!\n");
    } else {
      printf("Passed!!!\n");
    }
  } else {
    printf("Must have N %% VECTOR_WIDTH == 0 for this problem (VECTOR_WIDTH is %d)\n", VECTOR_WIDTH);
  }

  delete [] values;
  delete [] exponents;
  delete [] output;
  delete [] gold;

  return 0;
}

void usage(const char* progname) {
  printf("Usage: %s [options]\n", progname);
  printf("Program Options:\n");
  printf("  -s  --size <N>     Use workload size N (Default = 16)\n");
  printf("  -l  --log          Print vector unit execution log\n");
  printf("  -?  --help         This message\n");
}

void initValue(float* values, int* exponents, float* output, float* gold, unsigned int N) {

  for (unsigned int i=0; i<N+VECTOR_WIDTH; i++)
  {
    // random input values
    values[i] = -1.f + 4.f * static_cast<float>(rand()) / RAND_MAX;
    exponents[i] = rand() % EXP_MAX;
    output[i] = 0.f;
    gold[i] = 0.f;
  }

}

bool verifyResult(float* values, int* exponents, float* output, float* gold, int N) {
  int incorrect = -1;
  float epsilon = 0.00001;
  for (int i=0; i<N+VECTOR_WIDTH; i++) {
    if ( abs(output[i] - gold[i]) > epsilon ) {
      incorrect = i;
      break;
    }
  }

  if (incorrect != -1) {
    if (incorrect >= N)
      printf("You have written to out of bound value!\n");
    printf("Wrong calculation at value[%d]!\n", incorrect);
    printf("value  = ");
    for (int i=0; i<N; i++) {
      printf("% f ", values[i]);
    } printf("\n");

    printf("exp    = ");
    for (int i=0; i<N; i++) {
      printf("% 9d ", exponents[i]);
    } printf("\n");

    printf("output = ");
    for (int i=0; i<N; i++) {
      printf("% f ", output[i]);
    } printf("\n");

    printf("gold   = ");
    for (int i=0; i<N; i++) {
      printf("% f ", gold[i]);
    } printf("\n");
    return false;
  }
  printf("Results matched with answer!\n");
  return true;
}

// computes the absolute value of all elements in the input array
// values, stores result in output
void absSerial(float* values, float* output, int N) {
  for (int i=0; i<N; i++) {
    float x = values[i];
    if (x < 0) {
      output[i] = -x;
    } else {
      output[i] = x;
    }
  }
}


// implementation of absSerial() above, but it is vectorized using CS149 intrinsics
void absVector(float* values, float* output, int N) {
  __cs149_vec_float x;
  __cs149_vec_float result;
  __cs149_vec_float zero = _cs149_vset_float(0.f);
  __cs149_mask maskAll, maskIsNegative, maskIsNotNegative;

//  Note: Take a careful look at this loop indexing.  This example
//  code is not guaranteed to work when (N % VECTOR_WIDTH) != 0.
//  Why is that the case?
// 仔细看看这个循环索引。这个例子当（N % VECTOR_WIDTH） ！= 0时，不能保证代码正常工作。为什么会这样？
  for (int i=0; i<N; i+=VECTOR_WIDTH) {

    //每个函数操作都是根据每个下标i对应的mask[i]是否为1来进行操作

    // All ones
    maskAll = _cs149_init_ones();

    // All zeros
    maskIsNegative = _cs149_init_ones(0);

    // Load vector of values from contiguous memory addresses 从连续内存地址加载值向量
    _cs149_vload_float(x, values+i, maskAll);               // x = values[i];

    // Set mask according to predicate
    // 遍历x[0]-x[VECTOR_WIDTH - 1], 如果x[i]小于0，那么maskIsNegative[i] = 1
    _cs149_vlt_float(maskIsNegative, x, zero, maskAll);     // if (x < 0) {

    // Execute instruction using mask ("if" clause)
    // 如果maskIsNegative[i] = 1, 则执行result[i]=zero-x的操作，否则result[i]不变
    _cs149_vsub_float(result, zero, x, maskIsNegative);      //   output[i] = -x;

    // Inverse maskIsNegative to generate "else" mask
    maskIsNotNegative = _cs149_mask_not(maskIsNegative);     // } else {

    // Execute instruction ("else" clause)
    _cs149_vload_float(result, values+i, maskIsNotNegative); //   output[i] = x; }

    // Write results back to memory
    _cs149_vstore_float(output+i, result, maskAll);
  }
}


// accepts an array of values and an array of exponents
//
// For each element, compute values[i]^exponents[i] and clamp value to
// 9.999.  Store result in output.
void clampedExpSerial(float* values, int* exponents, float* output, int N) {
  for (int i=0; i<N; i++) {
    float x = values[i];
    int y = exponents[i];
    if (y == 0) {
      output[i] = 1.f;
    } else {
      float result = x;
      int count = y - 1;
      while (count > 0) {
        result *= x;
        count--;
      }
      if (result > 9.999999f) {
        result = 9.999999f;
      }
      output[i] = result;
    }
  }
}

void clampedExpVector(float* values, int* exponents, float* output, int N) {

  //
  // CS149 STUDENTS TODO: Implement your vectorized version of
  // clampedExpSerial() here.
  //
  // Your solution should work for any value of
  // N and VECTOR_WIDTH, not just when VECTOR_WIDTH divides N
  //

  __cs149_vec_float x;
  __cs149_vec_int y;
  __cs149_vec_float result;
  __cs149_vec_float zero_f = _cs149_vset_float(0.f);
  __cs149_vec_int zero_i = _cs149_vset_int(0);
  __cs149_vec_int one_i = _cs149_vset_int(1);
  __cs149_vec_float nine_999 = _cs149_vset_float(9.999999f);
  __cs149_mask maskAll, maskOne;
  __cs149_mask maskIsZero; // 指数为0的mask
  __cs149_mask maskIsDone; // 所有的数字是否完成计算的mask
  __cs149_mask greater_than_9_999; // 大于 9.999 的 mask

  for (int i = 0; i < N; i += VECTOR_WIDTH)
  {
    // All ones
    maskAll = _cs149_init_ones(min(N - i, VECTOR_WIDTH));
    maskOne = _cs149_init_ones();
    // All zeros
    maskIsZero = _cs149_init_ones(0);

    // 所有合法数字的完成情况都初始化为1，表示未完成，剩余的位置是0，表示已完成
    maskIsDone = _cs149_init_ones(min(N - i, VECTOR_WIDTH));

    // x = value[i] 获取底数
    _cs149_vload_float(x, values + i, maskAll);
    // y = exponents[i] 获取指数
    _cs149_vload_int(y, exponents + i, maskAll);

    // 将结果先全都初始化为1，再判断指数如果大于0，则进行操作，否则不操作
    _cs149_vset_float(result, 1.f, maskAll); // 将结果初始化为 1

    // 将 大于 9.999 的 mask 置为 0
    greater_than_9_999 = _cs149_init_ones(0); // 初始化为 0

    // 计算的思路：每个数字记录是否已经完成计算，所有需要一个新的mask
    // 如果有数字没计算完成，则进行计算

    //如果指数为0，则已经完成计算
    // 这里为何标记位是maskOne而不是maskAll? 因为不是整除，所以如果最后不满VECTOR_WIDTH个，少的位置应该显示已完成
    _cs149_veq_int(maskIsZero, y, zero_i, maskOne);
    // 反转，exp为0，标记为0，方便后续操作
    maskIsZero = _cs149_mask_not(maskIsZero); 
    //// 如果指数为 0, 则表示计算结束
    maskIsDone = _cs149_mask_and(maskIsDone, maskIsZero);

    while (_cs149_cntbits(maskIsDone) > 0)
    {
      _cs149_vmult_float(result, result, x, maskIsDone); // 计算一次乘方
      _cs149_vsub_int(y, y, one_i, maskIsDone); // 指数自减

      _cs149_vgt_float(greater_than_9_999, result, nine_999, maskIsDone); // 如果结果大于 9.999, 则标记为 1
      _cs149_vset_float(result, 9.999999f, greater_than_9_999); // 如果结果大于 9.999, 则将结果设置为 9.999

      // 更新 maskIsDone
      maskIsZero = _cs149_init_ones(0); // 重新初始化 maskIsZero
      _cs149_veq_int(maskIsZero, y, zero_i, maskOne); // 如果 exponent == 0, 则标记为 1 表示计算结束，否则标记为 0

      __cs149_mask new_finished = _cs149_mask_or(maskIsZero, greater_than_9_999); // 如果指数为 0 或结果大于 9.999, 则表示计算结束，用 1 表示

      maskIsZero = _cs149_mask_not(new_finished); // 反转，计算结束的位置用 0 表示，计算未结束的位置用 1 表示
      maskIsDone = _cs149_mask_and(maskIsDone, maskIsZero); // 如果指数为 0, 则表示计算结束
      // maskIsDone = _cs149_mask_and(maskIsDone, mask_lt_N); // 保险起见，再和 mask_lt_N 取交集，保证索引无效的部分为 0
    }
    _cs149_vstore_float(output + i, result, maskAll); // 将结果存储到 output 中

    addUserLog("clampedExpVector");
  }
  
}

// returns the sum of all elements in values
float arraySumSerial(float* values, int N) {
  float sum = 0;
  for (int i=0; i<N; i++) {
    sum += values[i];
  }

  return sum;
}

// returns the sum of all elements in values
// You can assume N is a multiple of VECTOR_WIDTH
// You can assume VECTOR_WIDTH is a power of 2
float arraySumVector(float* values, int N) {
  
  //
  // CS149 STUDENTS TODO: Implement your vectorized version of arraySumSerial here
  //
  __cs149_mask maskAllOne = _cs149_init_ones(VECTOR_WIDTH);
  
  __cs149_vec_float vec_sum = _cs149_vset_float(0.f);
  
  __cs149_vec_float x;

  float sum = 0;
    
  for (int i=0; i<N; i+=VECTOR_WIDTH) 
  {
    _cs149_vload_float(x, values + i, maskAllOne); // 从 values[i] 开始，加载 VECTOR_WIDTH 个元素到 v_elems
    _cs149_vadd_float(vec_sum, vec_sum, x, maskAllOne); // 将 v_elems 加到 v_sum 上
    // for (int j = 0; j < VECTOR_WIDTH; j ++) sum += vec_sum.value[j];
  }
  for (int i = 0; i < VECTOR_WIDTH; i ++) sum += vec_sum.value[i];
  return sum;
}

