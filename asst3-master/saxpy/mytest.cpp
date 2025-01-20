#include <bits/stdc++.h>
using namespace std;

class P
{
    private:
        int x;
    public:
        P();
        friend void cal(P p);
};

void cal(P p)
{
    int a = p.x;
}

int main()
{
    char ch[] = "xxxx!";
    int len = strlen(ch);
    int l = sizeof(ch) / sizeof(ch[0]);
    cout << len << '\n' << l;
}
