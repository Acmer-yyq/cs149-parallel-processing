#ifndef _ITASKSYS_H
#define _ITASKSYS_H
#include <vector>

typedef int TaskID;

class IRunnable {
    public:
        virtual ~IRunnable();

        /*
          Executes an instance of the task as part of a bulk task launch.
          
           - task_id: the current task identifier. This value will be
              between 0 and num_total_tasks-1.
              
           - num_total_tasks: the total number of tasks in the bulk
             task launch.
         */
        virtual void runTask(int task_id, int num_total_tasks) = 0;
};

class ITaskSystem {
    public:
        /*
          Instantiates a task system. 实例化一个任务系统。

           - num_threads: the maximum number of threads that the task system
             can use.
         */
        ITaskSystem(int num_threads);
        virtual ~ITaskSystem();
        virtual const char* name() = 0;

        /*
          Executes a bulk task launch of num_total_tasks.  Task
          execution is synchronous with the calling thread, so run()
          will return only when the execution of all tasks is
          complete.
          执行num_total_tasks的批量进程启动。任务执行与调用线程是同步的，因此run（）只会在所有任务执行完毕时返回。
        */
        virtual void run(IRunnable* runnable, int num_total_tasks) = 0;

        /*
          Executes an asynchronous bulk task launch of
          num_total_tasks, but with a dependency on prior launched
          tasks.
          执行num_total_tasks的异步批量任务启动，但依赖于之前启动的任务。


          The task runtime must complete execution of the tasks
          associated with all bulk task launches referenced in the
          array `deps` before beginning execution of *any* task in
          this bulk task launch.
          在开始执行这个批量任务启动中的* *任何* *任务之前，任务运行时必须完成与数组`deps`中引用的所有批量任务启动相关的任务的执行。

          The caller must invoke sync() to guarantee completion of the
          tasks in this bulk task launch.
          调用者必须调用sync（）来保证在这个批量任务启动中完成任务。
 
          Returns an identifer that can be used in subsequent calls to
          runAsnycWithDeps() to specify a dependency of some future
          bulk task launch on this bulk task launch.
          返回一个标识符，该标识符可在后续调用runAsnycWithDeps（）时使用，以便在此批量任务启动时指定某个未来批量任务启动的依赖项。
         */
        virtual TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                        const std::vector<TaskID>& deps) = 0;

        /*
          Blocks until all tasks created as a result of **any prior**
          runXXX calls are done.
          阻塞，直到**之前的任何**runXXX调用创建的所有任务都完成。
         */
        virtual void sync() = 0;
};
#endif
