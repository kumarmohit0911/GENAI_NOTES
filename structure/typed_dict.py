from typing import TypedDict

class Person(TypedDict):
	name : str
	age : int

newperson: Person = {'name': 'mohit', 'age': 35}

print(newperson)
