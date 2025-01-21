# Assignment 5: Big Graph Processing in OpenMP #

**Due: Fri Dec 6th, 11:59PM PT (No late submission allowed)**

**84 points total** 

If you complete this assignment, you will receive up to 10 bonus points on one of the regular programming assignments (PA1-PA4). However, this extra credit can only boost an assignment to 100 points.

## Overview ##

In this assignment, you will implement  [breadth-first search](https://en.wikipedia.org/wiki/Breadth-first_search) (BFS). A good implementation of this assignment will be able to run this algorithm on graphs containing hundreds of millions of edges on a multi-core machine in only seconds.

在这个作业中，您将实现[广度优先搜索](https://en.wikipedia.org/wiki/Breadth-first_search) （BFS）。如果能很好地实现这个分配，那么在多核机器上对包含数亿条边的图运行这个算法只需几秒钟。

## Environment Setup ##

Final grading of this assignment will be performed on the Myth machines.

The assignment starter code is available on [Github](https://github.com/stanford-cs149/biggraphs-ec). Please clone the Assignment 5 starter code using:

```
git clone https://github.com/stanford-cs149/biggraphs-ec.git
```

#### Background: Learning OpenMP ####

In this assignment we'd like you to use [OpenMP](http://openmp.org/) for multi-core parallelization. OpenMP is an API and set of C-language extensions that provides compiler support for parallelism. You can also use OpenMP to tell the compiler to parallelize iterations of `for` loops, and to manage mutual exclusion. It is well documented online, but here is a brief example of parallelizing a `for` loop, with mutual exclusion.

在这个赋值任务中，我们希望你使用OpenMP进行多核并行。OpenMP是一个API和一组c语言扩展，它为并行提供编译器支持。你还可以使用OpenMP告诉编译器对for循环的迭代进行并行化，并管理互斥。这方面的文档在网上有很好的介绍，这里只是一个简单的例子，说明如何在互斥的情况下对for循环进行并行化。

```c
/* The iterations of this for loop may be parallelized by the compiler */      
#pragma omp parallel for                                                      
for (int i = 0; i < 100; i++) {  

    /* different iterations of this part of the loop body may be
        run in parallel on different cores */

    #pragma omp critical                                                          
    {
    /* This block will be executed by at most one thread at a time. */
    printf("Thread %d got iteration %lu\n", omp_get_thread_num(), i);           
    }                                                                             
}
```
Please see OpenMP documentation for the syntax for how to tell OpenMP to use different forms of static or dynamic scheduling. (For example, `omp parallel for schedule(dynamic 100)` distributes iterations to threads using dynamic scheduling with a chunk size of 100 iterations).  You can think of the implementation as a dynamic work queue where threads in the thread pool pull off 100 iterations at once, like what [we talked about in these lecture slides](https://gfxcourses.stanford.edu/cs149/fall24/lecture/perfopt1/slide_11).

请参阅OpenMP文档，了解如何告诉OpenMP使用不同形式的静态或动态调度的语法。（例如，`omp parallel For schedule(dynamic 100)`使用块大小为100的动态调度将迭代分配给线程）。您可以将实现视为一个动态工作队列，其中线程池中的线程一次完成100次迭代，就像[我们在这些讲座幻灯片中讨论的]（https://gfxcourses.stanford.edu/cs149/fall24/lecture/perfopt1/slide_11）那样。    
Here is an example for an atomic counter update in OpenMP.

```c
int my_counter = 0;
#pragma omp parallel for                                                        
for (int i = 0; i < 100; i++) {                                                      
    if ( ... some condition ...) {
        #pragma omp atomic
        my_counter++;
    }
}
```
We expect you to be able to read OpenMP documentation on your own (Google will be very helpful), but here are some useful links to get you started:

我们希望您能够自己阅读OpenMP文档（谷歌将非常有用），但这里有一些有用的链接以帮助您开始：

 * The OpenMP 3.0 specification: <http://www.openmp.org/mp-documents/spec30.pdf>.
 * An OpenMP cheat sheet <http://openmp.org/mp-documents/OpenMP3.1-CCard.pdf>.
 * OpenMP has support for reductions on shared variables, and for declaring thread-local copies of variables.
 * This is a nice guide for the `omp parallel_for` directives: <http://www.inf.ufsc.br/~bosco.sobral/ensino/ine5645/OpenMP_Dynamic_Scheduling.pdf>

#### Background: Representing Graphs ####

The starter code operates on directed graphs, whose implementation you can find in `graph.h` and `graph_internal.h`.  We recommend you begin by understanding the graph representation in these files. A graph is represented by an array of edges (both `outgoing_edges` and `incoming_edges`), where each edge is represented by an integer describing the id of the destination vertex.  Edges are stored in the graph sorted by their source vertex, so the source vertex is implicit in the representation.  This makes for a compact representation of the graph, and also allows it to be stored contiguously in memory.  For example, to iterate over the outgoing edges for all nodes in the graph, you'd use the following code which makes use of convenient helper functions defined in `graph.h` (and implemented in `graph_internal.h`):

初始代码操作有向图，你可以在`graph.h`和`graph_internal.h`中找到它的实现。我们建议您从理解这些文件中的图形表示开始。一个图由一个边数组（`outgoing_edges`和`incoming_edges`）表示，其中每条边都由一个描述目标顶点id的整数表示。图中的边按源顶点排序存储，因此源顶点在表示中是隐式的。这使得图的表示更紧凑，也允许它在内存中连续存储。例如，要遍历图中所有节点的出线边，你可以使用以下代码，这些代码使用了定义在`graph.h`中的辅助函数（在`graph_internal.h`中实现）：

```c
for (int i=0; i<num_nodes(g); i++) {
    // Vertex is typedef'ed to an int. Vertex* points into g.outgoing_edges[]
    const Vertex* start = outgoing_begin(g, i);
    const Vertex* end = outgoing_end(g, i);
    for (const Vertex* v=start; v!=end; v++)
    printf("Edge %u %u\n", i, *v);
}
```

#### Dataset

In this project, you will use a large graph dataset to test the performance. The dataset can be found depending on your setup:

- If you are working on a myth machine, the path to graphs directory is `/afs/ir.stanford.edu/class/cs149/data/asst3_graphs/`
- If you are working on your local machine, the dataset can be downloaded from <http://cs149.stanford.edu/cs149asstdata/all_graphs.tgz>. You can download the dataset using `wget http://cs149.stanford.edu/cs149asstdata/all_graphs.tgz`, and then untar it with `tar -xzvf all_graphs.tgz`. Be careful, this is a 3 GB download.

Some interesting real-world graphs include:

 * com-orkut_117m.graph 
 * oc-pokec_30m.graph
 * soc-livejournal1_68m.graph

Your useful synthetic, but large graphs include:

 * random_500m.graph
 * rmat_200m.graph

There are also some very small graphs for testing.  If you look in the `/tools` directory of the starter code, you'll notice a useful program called `graphTools.cpp` that can be used to make your own graphs as well.

## Part 1: Parallel "Top Down" Breadth-First Search (20 points) ##

Breadth-first search (BFS) is a common algorithm that might have seen in a prior algorithms class (See [here](https://www.hackerearth.com/practice/algorithms/graphs/breadth-first-search/tutorial/) and [here](https://www.youtube.com/watch?v=oDqjPvD54Ss) for helpful references.)
Please familiarize yourself with the function `bfs_top_down()` in `bfs/bfs.cpp`, which contains a sequential implementation of BFS. The code uses BFS to compute the distance to vertex 0 for all vertices in the graph. You may wish to familiarize yourself with the graph structure defined in `common/graph.h` as well as the simple array data structure `vertex_set` (`bfs/bfs.h`), which is an array of vertices used to represent the current frontier of BFS.

广度优先搜索（BFS）是一种常见的算法，可能在之前的算法类中见过（请参阅[这里]（https://www.hackerearth.com/practice/algorithms/graphs/breadth-first-search/tutorial/）和[这里]（https://www.youtube.com/watch?v=oDqjPvD54Ss）以获取有用的参考资料。）
请熟悉`bfs/bfs.cpp`中的`bfs_top_down()`函数，它包含bfs的顺序实现。代码使用BFS计算图中所有顶点到顶点0的距离。你可能希望熟悉`common/graph.h`中定义的图结构，以及简单的数组数据结构`vertex_set` (`bfs/bfs.h`)，它是一个顶点数组，用于表示当前bfs的前沿。

You can run bfs using:

    ./bfs <PATH_TO_GRAPHS_DIRECTORY>/rmat_200m.graph

where `<PATH_TO_GRAPHS_DIRECTORY>` is the path to the directory containing the graph files (see the "Dataset" section above).

When you run `bfs`, you'll see execution time and the frontier size printed for each step in the algorithm.  Correctness will pass for the top-down version (since we've given you a correct sequential implementation), but it will be slow.  (Note that `bfs` will report failures for a "bottom up" and "hybrid" versions of the algorithm, which you will implement later in this assignment.)

In this part of the assignment your job is to parallelize top-down BFS. You'll need to focus on identifying parallelism, as well as inserting the appropriate synchronization to ensure correctness. We wish to remind you that you __should not__ expect to achieve near-perfect speedups on this problem (we'll leave it to you to think about why!). 

当你运行`bfs`时，你将看到算法中每一步的执行时间和边界大小。自顶向下的版本也能保证正确性（因为我们已经给出了正确的顺序实现），但速度会很慢。（注意，对于“自底向上”和“混合”版本的算法，`bfs`将报告失败，您将在稍后的赋值中实现该算法。）

在这部分任务中，你的工作是并行化自顶向下的BFS。你需要专注于识别并行性，以及插入适当的同步以确保正确性。我们想提醒你，你不应该期望在这个问题上获得近乎完美的加速（我们将留给你思考为什么！）。

__Tips/Hints:__

* Always start by considering what work can be done in parallel.
* Some parts of the computation may need to be synchronized, for example, by wrapping the appropriate code within a critical region using `#pragma omp critical` or `#pragma omp atomic`.  __However, in this problem you should think about how to make use of the simple atomic operation called `compare and swap`.__  You can read about [GCC's implementation of compare and swap](https://gcc.gnu.org/onlinedocs/gcc-9.4.0/gcc/_005f_005fsync-Builtins.html), which is exposed to C code as the function `__sync_bool_compare_and_swap`.  If you can figure out how to use compare-and-swap for this problem, you will achieve much higher performance than using a critical region. 
* Updating a shared counter can be done efficiently using `#pragma omp atomic` before a line like `counter++;`. 
* Are there conditions where it is possible to avoid using `compare_and_swap`?  In other words, when you *know* in advance that the comparison will fail?
* There is a preprocessor macro `VERBOSE` to make it easy to disable useful print per-step timings in your solution (see the top of `bfs/bfs.cpp`).  In general, these printfs occur infrequently enough (only once per BFS step) that they do not notably impact performance, but if you want to disable the printfs during timing, you can use this `#define` as a convenience.
* __Tips /提示:__

  *总是从考虑哪些工作可以并行完成开始。
  *计算的某些部分可能需要同步，例如，使用`#pragma omp critical`或`#pragma omp atomic`将适当的代码包装在临界区中。然而，在这个问题中，你应该考虑如何使用简单的原子操作`compare and swap`。你可以阅读有关[GCC对比较和交换的实现](https://gcc.gnu.org/onlinedocs/gcc-9.4.0/gcc/_005f_005fsync-Builtins.html)，它以`__sync_bool_compare_and_swap`函数的形式暴露给C代码。如果你能想出如何使用compare-and-swap来解决这个问题，就会比使用临界区获得更高的性能。
  *使用`#pragma omp atomic`可以高效地更新共享计数器，例如`counter++；`。
  *是否存在可以避免使用`compare_and_swap`的情况？换句话说，当你提前* *知道* *比较会失败时？
  *在解决方案中，有一个预处理器宏`VERBOSE`可以轻松禁用有用的每步打印计时（参见`bfs/bfs.cpp`的顶部）。一般来说，这些printfs出现的频率很低（每个BFS步骤只出现一次），因此它们不会显著影响性能，但如果您想在计时期间禁用printfs，则可以使用此`#define`作为方便。

## Part 2: "Bottom Up" BFS (25 points) ##

Think about what behavior might cause a performance problem in the BFS implementation from Part 1.2.  An alternative implementation of a breadth-first search step may be more efficient in these situations.  Instead of iterating over all vertices in the frontier and marking all vertices adjacent to the frontier, it is possible to implement BFS by having *each vertex check whether it should be added to the frontier!*  Basic pseudocode for the algorithm is as follows:

考虑一下在1.2部分的BFS实现中，什么行为可能导致性能问题。在这种情况下，广度优先搜索的另一种实现方式可能更有效。不必遍历边界中的所有顶点并标记与边界相邻的所有顶点，可以通过让*每个顶点检查是否应该添加到边界来实现BFS ！*算法的基本伪代码如下：

```
    for each vertex v in graph:
        if v has not been visited AND 
           v shares an incoming edge with a vertex u on the frontier:
              add vertex v to frontier;
```

This algorithm is sometimes referred to as a "bottom up" implementation of BFS, since each vertex looks "up the BFS tree" to find its ancestor. (As opposed to being found by its ancestor in a "top down" fashion, as was done in Part 1.2.)

这个算法有时被称为BFS的“自底向上”实现，因为每个顶点都会“向上查找BFS树”以找到它的祖先。（而不是像1.2部分那样，被其祖先以“自顶向下”的方式找到。）

Please implement a bottom-up BFS to compute the shortest path to all the vertices in the graph from the root (see `bfs_bottom_up()` in `bfs/bfs.cpp`). Start by implementing a simple sequential version. Then parallelize your implementation.

请实现一个自底向上的BFS来计算从根节点到图中所有顶点的最短路径（参见` BFS / BFS .cpp`中的`bfs_bottom_up()`）。首先实现一个简单的顺序版本。然后并行化你的实现。

__Tips/Hints:__

* It may be useful to think about how you represent the set of unvisited nodes.  Do the top-down and bottom-up versions of the code lend themselves to different implementations?  
* How do the synchronization requirements of the bottom-up BFS change?

__Tips /提示:__
*考虑如何表示未访问的节点集合可能是有用的。自上而下和自下而上的代码版本是否适合不同的实现？
*自底向上BFS的同步需求如何变化？

## Part 3: Hybrid BFS (25 points) ##

Notice that in some steps of the BFS, the "bottom up" BFS is significantly faster than the top-down version.  In other steps, the top-down version is significantly faster.  This suggests a major performance improvement in your implementation, if __you could dynamically choose between your "top down" and "bottom up" formulations based on the size of the frontier or other properties of the graph!__  If you want a solution competitive with the reference one, your implementation will likely have to implement this dynamic optimization.  Please provide your solution in `bfs_hybrid()` in `bfs/bfs.cpp`.

请注意，在BFS的某些步骤中，“自底向上”的BFS比自顶向下的版本要快得多。在其他步骤中，自上而下的版本要快得多。如果您可以根据边界的大小或图的其他属性在“自顶向下”和“自底向上”公式之间进行动态选择，这表明您的实现中有重大的性能改进！__如果你想要一个与参考方案竞争的解决方案，你的实现可能必须实现这种动态优化。请在`bfs/bfs.cpp`的`bfs_hybrid()`中提供你的解决方案。

__Tips/Hints:__

* If you used different representations of the frontier in Parts 1.2 and 1.3, you may have to convert between these representations in the hybrid solution.  How might you efficiently convert between them? Is there an overhead in doing so?

You can run our grading script via: `./bfs_grader <path to graphs directory>`, which will report correctness and a performance points score for a number of graphs.

__Tips /提示:__

*如果你在第1.2和1.3部分中使用了不同的边界表示，你可能需要在混合解决方案中在这些表示之间进行转换。如何高效地在它们之间进行转换？这样做会有开销吗？

你可以通过：`来运行我们的评分脚本。/bfs_grader <到graphs目录的路径> '，它将报告正确性和一些图形的性能分数。

## Grading and Handin ##

Along with your code, we would like you to hand in a clear but concise high-level description of how your implementation works as well as a brief description of how you arrived at your solutions. Specifically address approaches you tried along the way, and how you went about determining how to optimize your code (For example, what measurements did you perform to guide your optimization efforts?).

Aspects of your work that you should mention in the write-up include:

1. Include both partners' names at the top of your write-up.
2. Run bfs_grader on a Myth machine and insert a copy of the score table in your solutions. **We will use Myth machines to grade your code.**
3. Describe the process of optimizing your code:
 * In Part 1 (Top Down) and 2 (Bottom Up), where is the synchronization in each of your solutions? Do you do anything to limit the overhead of synchronization?
 * In Part 3 (Hybrid), did you decide to switch between the top-down and bottom-up BFS implementations dynamically? How did you decide which implementation to use?
 * Why do you think your code (and the staff reference) is unable to achieve perfect speedup? (Is it workload imbalance? communication/synchronization? data movement?)

## Points Distribution ##

The 84 points on this assignment are allotted as follows:

* 70 points:  BFS performance
* 14 points:  Write-up

If you earn `x` points on this assignment, we will boost your grade on any prior programming assignment by `(x/84) * 10` points, rounded to the nearest tenth.

## Hand-in Instructions ##

Please submit your work using Gradescope.

1. __Please submit your writeup as a PDF in the Gradescope assignment Programming Assignment 5 (Writeup).__
2. __To submit your code, run `sh create_submission.h` to generate a `tar.gz` file and submit it to Programming Assignment 5 (Code).__ We only look that your `bfs/bfs.cpp` and `bfs/bfs.h` file, so do not change any other files. Before submitting the source files, make sure that all code is compilable and runnable! We should be able to simply make, then execute your programs in the `/bfs`  directories without manual intervention. 

Our grading scripts will rerun the checker code allowing us to verify your score matches what you submitted in your writeup.  We may also run your code on other datasets to further examine its correctness.
