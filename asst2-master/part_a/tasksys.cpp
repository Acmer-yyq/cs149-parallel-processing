#include "tasksys.h"
#include <thread>
#include <queue>
#include <functional>
#include <mutex>


IRunnable::~IRunnable() {}

ITaskSystem::ITaskSystem(int num_threads) {}
ITaskSystem::~ITaskSystem() {}

/*
 * ================================================================
 * Serial task system implementation
 * ================================================================
 */

const char* TaskSystemSerial::name() {
    return "Serial";
}

TaskSystemSerial::TaskSystemSerial(int num_threads): ITaskSystem(num_threads) {
}

TaskSystemSerial::~TaskSystemSerial() {}

void TaskSystemSerial::run(IRunnable* runnable, int num_total_tasks) {
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemSerial::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                          const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemSerial::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelSpawn::name() {
    return "Parallel + Always Spawn";
}

TaskSystemParallelSpawn::TaskSystemParallelSpawn(int num_threads): ITaskSystem(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
    this->num_threads = num_threads;
}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Part A.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    // for (int i = 0; i < num_total_tasks; i++) {
    //     runnable->runTask(i, num_total_tasks);
    // }


    //1、采用静态分配：42.477ms
    // 在run函数中创建num_threads个线程，剩余的任务从头的线程开始分配任务，直到所有的任务分配完
    // 缺点：但是这种方式会难以兼顾所有的线程，run函数里的while不是按照空闲线程优先的原则调用线程的
    // std::vector<std::thread> vec(num_threads);
    // for (int i = 0; i < std::min(num_threads, num_total_tasks); i ++)
    // {
    //     vec[i] = std::thread([runnable, i, num_total_tasks](){
    //         runnable->runTask(i, num_total_tasks);
    //     });
   
    // }
    // if (num_threads < num_total_tasks)
    // {
    //     int idx = num_threads;
    //     while (idx < num_total_tasks)
    //     {
    //         int id = idx % num_threads;
    //         vec[id].join();
    //         vec[id] = std::thread([runnable, idx, num_total_tasks](){
    //             runnable->runTask(idx, num_total_tasks);
    //         });
    //         idx ++;
    //     }
    // }
    // for (std::size_t i = 0; i < vec.size(); i ++)
    // {
    //     vec[i].join();
    // }


    // 2、采用队列式任务分配方式：41.470ms
    // 这种方式实际上就是os内核进程调度的方式，进程的free_list实际上就是一个任务队列，等待cpu的核去调度
    // 这实际上是任务分配的两种不同的层级，把任务分配给线程由用户负责，把线程分配给处理器由os负责
    // 程序员也可以通过管理处理器亲和性（Affinity）来管理线程分配；cuda的线程块到gpu硬件的分配则是由硬件负责的
    // 创建任务队列，将num_total_tasks个任务塞入队列中，再创建num_threads个线程，由线程去队列抢任务，直到任务做完
    std::queue<std::function<void(void)>> task_queue;
    std::mutex task_mutex;
    std::vector<std::thread> vec(num_threads);
    // 所有作业入队
    for (int i = 0; i < num_total_tasks; i ++)
    {
        auto task = [&runnable, i, num_total_tasks](){
            runnable->runTask(i, num_total_tasks);
        };
        task_queue.push(task);
    }

    // 每个线程的执行
    for (int i = 0; i < num_threads; i ++)
    {
        auto work = [&task_queue, &task_mutex](){
            while (1)
            {
                std::unique_lock<std::mutex> lock(task_mutex);
                if (task_queue.empty())
                {
                    lock.unlock();
                    break;
                }
                auto task = std::move(task_queue.front());
                task_queue.pop();
                lock.unlock();
                task();
            }
            
        };

        vec[i] = std::thread(work);
    }
    for (std::size_t i = 0; i < vec.size(); i ++)
    {
        vec[i].join();
    }
}

TaskID TaskSystemParallelSpawn::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                 const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemParallelSpawn::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Spinning Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSpinning::name() {
    return "Parallel + Thread Pool + Spin";
}

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads)
: ITaskSystem(num_threads), num_threads(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //

    //创建线程池
    // 方式一：
    this->is_finished = false;
    for (int i = 0; i < num_threads; i ++)
    {
        auto work = [&]()
        {
            while (1) 
            {
                std::unique_lock<std::mutex> lock(this->task_mutex);
                if (is_finished) break;
                if (this->task_queue.empty()) 
                {
                    lock.unlock();
                    continue;
                }
                std::function<void(void)> task = std::move(this->task_queue.front());
                this->task_queue.pop();
                lock.unlock();
                task();
            }
        };  
        this->vec_thread.push_back(std::thread(work));
    }    

    //方式二：
    // this->finished = false;
    // this->remain_tasks = 0;
    // for (int i = 0; i < num_threads; i++) 
    // {
    //     thread_vector.push_back(std::thread([&]() 
    //     {
    //         while (!finished) 
    //         {
    //             int cur_task_id;
    //             {
    //                 std::unique_lock<std::mutex> lk(this->task_mutex);
    //                 if (this->remain_tasks == 0)
    //                     continue;
    //                 cur_task_id = this->remain_tasks - 1;
    //                 this->remain_tasks--;
    //             }
    //             runnable->runTask(cur_task_id, this->num_total_tasks);
    //             this->unfinished_tasks--;
    //         }
    //     }));
    // }
}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() {
    // 方式一：
    std::unique_lock<std::mutex> lk(this->task_mutex);
    is_finished = true;
    lk.unlock();
    for (auto &thread : this->vec_thread) 
    {
        thread.join();
    }

    //方式二：
    // finished = true;
    // for (auto &thread : this->thread_vector) {
    //     thread.join();
    // }
}

void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Part A.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    // for (int i = 0; i < num_total_tasks; i++) {
    //     runnable->runTask(i, num_total_tasks);
    // }
    
    // 方式一：    
    std::unique_lock<std::mutex> lock(this->task_mutex); 

    for (int i = 0; i < num_total_tasks; i ++)
    {
        auto task = [&runnable, i, num_total_tasks](){
            runnable->runTask(i, num_total_tasks);
        };
    
        this->task_queue.push(task);
    }
    lock.unlock();
    
    while (true) 
    {
        std::unique_lock<std::mutex> lock(this->task_mutex); 
        if (task_queue.empty()) 
        {
            break;
        }
    }

    //方式二：
    // {
    //    std::unique_lock<std::mutex> lk(this->task_mutex);
    //     this->remain_tasks = num_total_tasks;
    //     this->num_total_tasks = num_total_tasks;
    //     this->unfinished_tasks = num_total_tasks;
    //     this->runnable = runnable;
    // }
    // while (this->unfinished_tasks) {
    // }
}

TaskID TaskSystemParallelThreadPoolSpinning::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                              const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemParallelThreadPoolSpinning::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Sleeping Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSleeping::name() {
    return "Parallel + Thread Pool + Sleep";
}

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads)
: ITaskSystem(num_threads), num_threads(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //

    // 方式一：
    this->is_finished = false;
    for (int i = 0; i < num_threads; i ++)
    {
        auto work = [&]()
        {
            while (true) 
            {
                std::unique_lock<std::mutex> lock(this->mtx);
                while (product.empty() && !is_finished) cv.wait(lock);

                if (is_finished) return;
                if (product.empty()) continue;
                auto task = std::move(this->product.front());
                this->product.pop();
                lock.unlock();
                task();
            }
        };  
        this->vec_thread.push_back(std::thread(work));
    }    

}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    //
    // TODO: CS149 student implementations may decide to perform cleanup
    // operations (such as thread pool shutdown construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //

    // 方式一：
    std::unique_lock<std::mutex> lk(this->mtx);
    is_finished = true;
    lk.unlock();
    cv.notify_all();
    for (auto &thread : this->vec_thread) 
    {
        thread.join();
    }
}

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Parts A and B.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    // for (int i = 0; i < num_total_tasks; i++) {
    //     runnable->runTask(i, num_total_tasks);
    // }

    // 方式一：

    //std::unique_lock<std::mutex> lock(this->mtx); 
    for (int i = 0; i < num_total_tasks; i ++)
    {
        std::unique_lock<std::mutex> lock(this->mtx); 
        auto task = [&runnable, i, num_total_tasks](){
            runnable->runTask(i, num_total_tasks);
        };
    
        this->product.push(task);
        cv.notify_one();
        lock.unlock();
        //std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    //lock.unlock();
    
    cv.notify_all();

    while (true) 
    {
        std::unique_lock<std::mutex> lock(this->mtx); 
        if (product.empty()) 
        {
            break;
        }
    }


}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                    const std::vector<TaskID>& deps) {


    //
    // TODO: CS149 students will implement this method in Part B.
    //

    return 0;
}

void TaskSystemParallelThreadPoolSleeping::sync() {

    //
    // TODO: CS149 students will modify the implementation of this method in Part B.
    //

    return;
}
