#include "tasksys.h"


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
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemSerial::sync() {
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
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelSpawn::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                 const std::vector<TaskID>& deps) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelSpawn::sync() {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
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

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads): ITaskSystem(num_threads) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() {}

void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelThreadPoolSpinning::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                              const std::vector<TaskID>& deps) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelThreadPoolSpinning::sync() {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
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

typedef int TaskID;

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads): ITaskSystem(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //

    kill_signal_ = false;
    task_id_gen_.store(0);
    num_threads_ = num_threads;
    auto runtask = [&]
    {
        while (true) 
        {
            std::unique_lock<std::mutex> work_lock(work_lock_);
            work_con_.wait(work_lock, [this]() 
            {
                return this->kill_signal_ || !this->work_q_.empty();
            });
            
            if (kill_signal_) break;
            
            // get task info
            // 给该线程分配任务
            auto task = std::move(work_q_.front());
            //taskTypeA task = work_q_.front();
            work_q_.pop();

            TaskID task_id = task.task_id;
            int num_total_tasks = task.num_total_tasks;
            int assigned_id = task.assigned_id;
            IRunnable* runnable = task.runnable;

            int my_assigned_id = assigned_id + 1;
            //如果该任务还尚未完成，则将未完成的部分入队
            if(my_assigned_id < (num_total_tasks -1))
            {
                work_q_.push(std::move(taskTypeA(runnable, num_total_tasks, my_assigned_id, task_id)));
            }
            work_lock.unlock();

            runnable->runTask(my_assigned_id, num_total_tasks);

            //对每个任务的完成情况进行更新
            completed_lock_.lock();
            auto cp = completed_m_[task_id];
            int completed_size = cp.second + 1;
            completed_m_[task_id] = std::make_pair(cp.first, completed_size);

            //如果该任务已完成，则唤醒被该任务阻塞的线程，即和该任务有数据依赖的其他任务
            if(completed_size == num_total_tasks)
            {
                completed_con_.notify_all();
            }
            completed_lock_.unlock();
        }
    };
    workers.resize(num_threads);
    for (int i = 0; i < num_threads; i ++) 
    {
        workers[i] = std::thread(runtask);
    }
}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    //
    // TODO: CS149 student implementations may decide to perform cleanup
    // operations (such as thread pool shutdown construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
    work_lock_.lock();
    kill_signal_ = true;
    work_lock_.unlock();
    work_con_.notify_all();
    for (int i=0; i<num_threads_; i ++)
    {
        workers[i].join();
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

    // 同步执行
    //一次run生成一个task，我们的任务系统会创建多线程，将一个task分配给多个线程并行执行，每个线程完成各自的work

    work_lock_.lock();
    completed_lock_.lock();
    // 注意这里一个要加上两把锁，因为只有在complete_m_也注册（初始化）过后才能发布任务
    TaskID task_id =  task_id_gen_.fetch_add(1);
    work_q_.push(std::move(taskTypeA(runnable, num_total_tasks, -1, task_id)));
    // work_q_.push(taskTypeA(runnable, num_total_tasks, -1, task_id));
    completed_m_[task_id] = std::make_pair(num_total_tasks, 0);
    completed_lock_.unlock();
    work_lock_.unlock();

    work_con_.notify_all();

    //同步执行，只有当这次的任务完成才能进行下一次任务，函数才能返回
    std::unique_lock<std::mutex> complete_lock(completed_lock_);
    completed_con_.wait(complete_lock, [this, task_id]()->bool
    {
        auto p = completed_m_[task_id];
        return p.second == p.first;
    });
    complete_lock.unlock();

    // work done
}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                    const std::vector<TaskID>& deps) {


    //
    // TODO: CS149 students will implement this method in Part B.
    //

    // for (int i = 0; i < num_total_tasks; i++) {
    //     runnable->runTask(i, num_total_tasks);
    // }

    // return 0;

    // 异步执行 
    // wait completed
    // 先得等钱去任务完成，才能执行
    std::unique_lock<std::mutex> complete_lock(completed_lock_);
    completed_con_.wait(complete_lock, [this, &deps]()->bool
    {
        for (auto task_id: deps)
        {
            auto p = this->completed_m_[task_id];
            if(p.second != p.first)
            {
                return false;
            }
        }
        return true;
    });
    complete_lock.unlock();


    // 发布任务后直接返回
    work_lock_.lock();
    completed_lock_.lock();
    TaskID task_id =  task_id_gen_.fetch_add(1);
    work_q_.push(std::move(taskTypeA(runnable, num_total_tasks, -1, task_id)));
    // work_q_.push(taskTypeA(runnable, num_total_tasks, -1, task_id));
    completed_m_[task_id] = std::make_pair(num_total_tasks, 0);
    completed_lock_.unlock();
    work_lock_.unlock();


    work_con_.notify_all();

    //异步执行，不用等这次的任务完成才能进行下一次任务，函数直接返回
    return task_id;
}

void TaskSystemParallelThreadPoolSleeping::sync() {

    //
    // TODO: CS149 students will modify the implementation of this method in Part B.
    //

    //同步处理，所有队列中的任务都得已完成，将队列中还未完成的任务放入新队列
    std::vector<TaskID> previous_tasks;
    completed_lock_.lock();
    for (auto& p :completed_m_)
    {
        auto task_id = p.first;
        int num_total_tasks = p.second.first;
        int completed_nums = p.second.second;
        if(num_total_tasks != completed_nums)
        {
            previous_tasks.push_back(std::move(task_id));
        }
    }
    completed_lock_.unlock();
    // wait
    //挂起，直到未完成的任务都完成了
    std::unique_lock<std::mutex> completed_lock(completed_lock_);
    completed_con_.wait(completed_lock, [this, &previous_tasks]()->bool
    {
        for (TaskID task_id: previous_tasks)
        {
            auto p = this->completed_m_[task_id];
            if(p.second != p.first)
            {
                return false;
            }
        }
        return true;
    });
    completed_lock.unlock();

    return;
}
