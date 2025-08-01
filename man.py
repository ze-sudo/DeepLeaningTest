class Man:
    def __init__(self, name):
        self.name = name
        print("Initialized!")

    def greet(self):
        print("Hello, my name is " + self.name)

    def work(self):
        print(self.name+"is working hard.")
    
m = Man("John")
m.greet()
m.work()